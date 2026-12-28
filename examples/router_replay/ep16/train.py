# Copyright 2026 Individual Contributor: kimchou825
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cross-host training replay, same logical BF16 weights per expert and per layer."""

import argparse
import gc
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from pipeline import Pipeline
from plan import materialize, plan
from stack import encode, execute, layer


def transfers(layout, rank):
    ids = layout[:, :-1].flatten().argsort()
    copies = layout[:, -1]
    origin = ids[copies.clip(min=0)] // (layout.shape[1] - 1)
    live = copies >= 0
    send = live & (origin == rank)
    recv = live & (np.arange(16) == rank)
    tx = send.astype(int).tolist()
    rx = np.bincount(origin[recv], minlength=16).tolist()
    entries = (ids[copies[send]] % (layout.shape[1] - 1)).tolist()
    return tx, rx, entries


@torch.no_grad()
def maintain(weights, links, back):
    for tensors, (tx, rx, indices) in zip(weights, links, strict=True):
        if tx is None:
            continue
        for weight in tensors:
            if back:
                w = weight.grad
                recv = w.new_empty((len(indices), *w.shape[1:]), dtype=torch.float32)
                send = w[-1:][: sum(rx)].float()
                dist.all_to_all_single(recv, send, tx, rx)
                for i in set(indices):
                    grad = w[i].float()
                    for j, slot in enumerate(indices):
                        if slot == i:
                            grad.add_(recv[j])
                    w[i].copy_(grad)
            else:
                send = torch.stack([weight[i] for i in indices]) if indices else weight[:0]
                recv = weight[-1:][: sum(rx)]
                dist.all_to_all_single(recv, send, rx, tx)


def rand(shape, scale):
    return torch.empty(shape, dtype=torch.bfloat16, device="cuda").normal_(std=scale)


@torch.no_grad()
def make_weights(layout, h, m):
    bank = []
    gen = torch.Generator(device="cuda")
    for idx, slots in enumerate(layout):
        a = torch.empty((len(slots), 2 * m, h), dtype=torch.bfloat16, device="cuda")
        b = a.new_empty((len(slots), h, m))
        for j, e in enumerate(slots):
            if e < 0:
                a[j].zero_()
                b[j].zero_()
            else:
                gen.manual_seed(617 + 1024 * idx + int(e))
                a[j].normal_(std=h**-0.5, generator=gen)
                b[j].normal_(std=m**-0.5, generator=gen)
        bank.append((a.requires_grad_(), b.requires_grad_()))
    return bank


def measure(model, rank, host, root, group, stream, inputs):
    with np.load(inputs / (model + ".npz")) as data:
        layouts = {a: data[a] for a in ("placed", "hcc")}
        n, r, sizes = (data[k] for k in ["native", "refill", "sizes"])
        h, m, experts = map(int, (data[k] for k in ["hidden", "intermediate", "experts"]))
    L, total, k = n.shape
    assert total == sizes.sum() and len(sizes) == 16
    layouts["base"] = np.broadcast_to(np.arange(experts).reshape(16, -1), (L, 16, experts // 16))
    arms = ["base", "placed", "hcc"]
    torch.manual_seed(1901 + rank)
    x = rand((int(sizes[rank]), h), 0.5).requires_grad_()
    seed = rand(x.shape, 0.1)
    p = torch.randn(L, len(x), k, device="cuda").softmax(-1).to(x.dtype).flatten(1).requires_grad_()
    plans = {}
    links = []
    ratios = {}
    for arm in arms:
        grid = layouts[arm]
        width = grid.shape[-1]
        qs = []
        peaks = 0
        for idx, ids in enumerate(grid):
            slots = r[idx] if arm == "hcc" else ids.ravel().argsort()[n[idx]]
            assert np.array_equal(ids.ravel()[slots], n[idx])
            peaks += np.bincount(slots.ravel(), minlength=width * 16).reshape(16, width).sum(1).max()
            q = plan(slots, sizes, width, rank)
            if arm == "hcc":
                links.append(transfers(ids, rank) if np.any(ids[:, -1] >= 0) else (None, None, None))
            qs.append(materialize(q))
        plans[arm] = qs
        ratios[arm] = float(peaks * 16 / n.size)
    with torch.no_grad():
        code = encode(torch.arange(len(x), device="cuda") + int(sizes[:rank].sum()))
        gates = torch.arange(1, k + 1, device="cuda", dtype=x.dtype).repeat(len(x))
        for arm in arms:
            for q in plans[arm]:
                y = layer(code, gates, None, q, host, True)
                assert torch.equal(y, code * (k * (k + 1) // 2))
                del q.ref, q.ref_branch
    refs = []
    grad_ref = []

    def run(trial, arm, serial=False):
        x.grad = p.grad = None
        slots = layouts[arm][:, rank, :].copy()
        if arm == "hcc":
            slots[:, -1] = -1
        weights = make_weights(slots, h, m)
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        torch.cuda.reset_peak_memory_stats()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        start = time.perf_counter()
        events[0].record()
        pipeline = None
        if arm == "hcc":
            if serial:
                maintain(weights, links, False)
            else:
                pipeline = Pipeline(weights, links, group, stream)
                pipeline.begin()
        events[1].record()
        y = execute(x, p, weights, plans[arm], host, seed, pipeline)
        events[2].record()
        if pipeline is not None:
            pipeline.finish()
        elif arm == "hcc":
            maintain(weights, links, True)
        events[3].record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        record = dict(
            rank=rank,
            model=model,
            trial=trial,
            arm=arm,
            positions=total,
            layers=L,
            k=k,
            experts=experts,
            ratio=ratios[arm],
            seconds=elapsed,
            peak=torch.cuda.max_memory_allocated() / 2**30,
            refresh=events[0].elapsed_time(events[1]),
            fb=events[1].elapsed_time(events[2]),
            merge=events[2].elapsed_time(events[3]),
        )
        if pipeline is not None:
            record.update(pipeline.details())
        if model.endswith("_04") and arm == "hcc" and trial <= 0:
            # DS uses one primary per layer; the other three models check every primary.
            selected = 1 if model.startswith("ds") else experts // 16
            for i, pair in enumerate(weights):
                for j, w in enumerate(pair):
                    value = w.grad[:selected].view(torch.int16).cpu()
                    if serial:
                        grad_ref.append(value)
                    else:
                        assert torch.equal(value, grad_ref[2 * i + j]), (
                            model,
                            rank,
                            i,
                            j,
                        )
            if serial:
                return
            grad_ref.clear()
            record["grad_tensors_exact"] = 2 * L * selected
        if not trial:
            for j, (name, t) in enumerate(zip(["output", "dx", "dp"], [y, x.grad, p.grad], strict=True)):
                assert t.isfinite().all()
                if arm == "base":
                    refs.append(t.float().clone())
                diff = t.float() - refs[j]
                record[name] = [
                    float(diff.square().sum()),
                    float(refs[j].square().sum()),
                ]
        with (root / f"rank-{rank}.jsonl").open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        if rank == 0:
            print(
                model,
                trial,
                arm,
                round(elapsed, 4),
                round(record["peak"], 2),
                flush=True,
            )
        del weights, y

    if model.endswith("_04"):
        run(-1, "hcc", True)
    for trial in range(3):
        for arm in arms if trial == 0 or trial % 2 else reversed(arms):
            run(trial, arm)
        refs.clear()
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=6))
    rank = dist.get_rank()
    assert dist.get_world_size() == 16
    host = [dist.new_group(list(range(i, i + 8))) for i in (0, 8)][rank // 8]
    torch.use_deterministic_algorithms(True, warn_only=True)
    group = dist.new_group(list(range(16)))
    stream = torch.cuda.Stream()
    if (args.output / f"rank-{rank}.jsonl").exists():
        raise FileExistsError("Choose a new output directory for each run")
    for name in args.models:
        for step in range(1, 13):
            measure(
                f"{name}_{step:02}",
                rank,
                host,
                args.output,
                group,
                stream,
                args.plans,
            )
            torch.cuda.empty_cache()
    dist.destroy_process_group(group)
    dist.barrier(device_ids=[torch.cuda.current_device()])
    dist.destroy_process_group(host)
    dist.destroy_process_group()
