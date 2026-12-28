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

"""CPU AdamW with early BF16 policy publication for synchronous FSDP2 rollouts."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch
from torch.optim._functional import adamw

from .bf16_candidates import candidate_kernel, local, patch_shard, prepare_shard, reference_shard
from .peer_policy import PeerPolicy, SharedPolicy
from .ssd_moments import SSDMoments


def _hyperparameters(group):
    return {key: group[key] for key in ("lr", "betas", "weight_decay", "eps")}


def _adamw(weight, grad, m, v, step, group):
    b1, b2 = group["betas"]
    adamw(
        [weight],
        [grad],
        [m],
        [v],
        [],
        [step],
        beta1=b1,
        beta2=b2,
        lr=group["lr"],
        weight_decay=group["weight_decay"],
        eps=group["eps"],
        amsgrad=False,
        maximize=False,
        fused=False,
        foreach=False,
    )


class EarlyReleaseAdamW(torch.optim.AdamW):
    """Keep a BF16 rollout copy while a single CPU worker updates the FP32 master.

    The sync trainer consumes one snapshot per generation. It joins the worker
    before the next master read. The serial control uses the same BF16 export.
    """

    def __init__(
        self,
        params,
        lr,
        betas,
        weight_decay,
        eps=1e-8,
        *,
        execution="overlap",
        verify=True,
        moment_dir=None,
        moment_keep_pct=0,
        shared_policy=False,
    ):
        super().__init__(
            params, lr=lr, betas=tuple(betas), weight_decay=weight_decay, eps=eps, foreach=False, fused=False
        )
        if execution not in ("serial", "overlap", "delta"):
            raise ValueError("execution must be serial, overlap or delta")
        self.overlap = execution != "serial"
        if shared_policy and execution == "delta":
            raise ValueError("A shared snapshot does not use peer delta exchange")
        self.peer = PeerPolicy() if execution == "delta" else SharedPolicy() if shared_policy else None
        self.verify = verify
        if moment_dir is None and moment_keep_pct:
            raise ValueError("moment_keep_pct requires a moment_dir")
        self._ssd = None
        if moment_dir is not None:
            # Each optimizer opens a private file. Multiple directories stripe ranks over local drives.
            paths = os.fspath(moment_dir).split(",")
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            self._ssd = SSDMoments(paths[rank % len(paths)], self.param_groups, moment_keep_pct)
        self._next_candidates = {}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-adamw")
        self._update = None
        self._preparation = None
        self._policy = {}
        self._export = None
        self._stats = {}
        self._iteration = 0
        self.total_steps = -1

    @torch.inference_mode(False)
    @torch.no_grad()
    def rollout_weights(self, model):
        """Return stable sharded weights without reading an in-flight master."""
        if self._export is None:
            self._export = model.state_dict()
            if isinstance(self.peer, SharedPolicy):
                self.peer.allocate(model.parameters())
            for name, p in model.named_parameters(remove_duplicate=False):
                if name not in self._export:
                    raise ValueError(f"No FSDP state_dict entry for {name}")
                if p not in self._policy:
                    if local(p).dtype != torch.float32 or local(p).device.type != "cpu":
                        raise ValueError("EarlyReleaseAdamW requires FP32 CPU shards")
                    if self.peer is not None:
                        self._policy[p] = self.peer.seed(p)
                    else:
                        policy = torch.empty_like(
                            p.detach(),
                            dtype=torch.bfloat16,
                            memory_format=torch.contiguous_format,
                            pin_memory=local(p).is_pinned(),
                        )
                        self._policy[p] = policy.copy_(p.detach())
                self._export[name] = self.peer.full[p] if self.peer is not None else self._policy[p]
            if isinstance(self.peer, SharedPolicy):
                self.peer.exchange(self._iteration)
        if self.peer is not None and self.verify:
            self.wait_for_master()
            self.peer.verify(self._iteration)
        # Weight sync follows the scheduler, so these are the next step's hyperparameters.
        last_update = self.total_steps > 0 and self._iteration >= self.total_steps
        if self.overlap and self._preparation is None and not last_update:
            self._preparation = self._worker.submit(self._prepare)
        return self._export.copy()

    def _pack(self, weight, state, group, timings):
        begin = perf_counter()
        packed = prepare_shard(weight, state, group)
        if self.verify:
            split = perf_counter()
            reference = reference_shard(weight, state, group)
            timings["fused_s"] += split - begin
            timings["reference_s"] += perf_counter() - split
            for actual, expected in zip(packed, reference, strict=True):
                for name, tensor in vars(actual).items():
                    if not torch.equal(tensor.view(torch.int32), getattr(expected, name).view(torch.int32)):
                        raise RuntimeError(f"Packed {name} differs from the reference at update {self._iteration + 1}")
        return packed

    @torch.no_grad()
    def _prepare(self):
        candidate_kernel()
        start = perf_counter()
        packed = {}
        timings = {"fused_s": 0.0, "reference_s": 0.0} if self.verify else {}
        if self._ssd:
            before = self._ssd.read_bytes
        for group in self.param_groups:
            options = _hyperparameters(group)
            for p in group["params"]:
                state = self.state.get(p)
                if not self._ssd or not state:
                    packed[p] = self._pack(p, state, options, timings)
                    continue
                # The scheduler can change lr after step(). Only reuse candidates
                # if their bound was computed with the next update's hyperparameters.
                prior, blocks = self._next_candidates.pop(p, (None, None))
                if prior == options:
                    packed[p] = blocks
                else:
                    packed[p] = []
                    weight = local(p).view(-1)
                    for part, m, v in self._ssd.blocks(p, initialized=True, write=False):
                        block = {"step": state["step"], "exp_avg": m, "exp_avg_sq": v}
                        packed[p].extend(self._pack(weight[part], block, options, timings))
        if self._ssd:
            timings["prepare_read_bytes"] = self._ssd.read_bytes - before
        return packed, start, perf_counter(), timings

    @torch.no_grad()
    def step(self, closure=None):
        """Publish from clipped gradients. The worker owns references until completion."""
        if closure is not None:
            raise ValueError("EarlyReleaseAdamW requires precomputed gradients")
        if self._export is None:
            raise RuntimeError("Synchronize the initial BF16 policy before the first update")
        self.wait_for_master()
        self._iteration += 1
        start = perf_counter()
        if self.overlap:
            if self._preparation is None:
                raise RuntimeError("Expected one optimizer step per synchronous rollout")
            packed, prepare_start, prepare_end, timings = self._preparation.result()
            self._preparation = None
        ready = perf_counter()
        jobs = []
        candidates = elements = 0
        for group in self.param_groups:
            options = _hyperparameters(group)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                n = int(state["step"].item()) if state else 0
                grad = local(p.grad).detach()
                if self.overlap:
                    blocks = packed.pop(p)
                    changes = self.peer.changes[p] if isinstance(self.peer, PeerPolicy) else None
                    patch_shard(local(self._policy[p]), blocks, grad, n, group, changes)
                    candidates += sum(block.indices.numel() for block in blocks)
                elements += grad.numel()
                jobs.append((p, grad, state, options))
        if not self.overlap:
            self._stats = self._update_master(jobs)
            for p, snapshot in self._policy.items():
                local(snapshot).copy_(local(p))
            if self.peer is not None:
                self.peer.exchange(self._iteration)
                self._stats["rank"] = self.peer.rank
            self._stats.update({"serial_s": perf_counter() - start, "optimizer_start": start})
            return
        self._stats = {
            "optimizer_start": start,
            **timings,
            "prepare_start": prepare_start,
            "prepare_end": prepare_end,
            "prepare_s": prepare_end - prepare_start,
            "prepare_wait_s": ready - start,
            "publish_s": perf_counter() - ready,
            "candidates": candidates,
            "elements": elements,
        }
        self._update = self._worker.submit(self._update_master, jobs)
        if self.peer is not None:
            self._stats["rank"] = self.peer.rank
            self.peer.exchange(self._iteration)

    def _stream_update(self, jobs):
        disk = self._ssd
        before_read, before_write = disk.read_bytes, disk.write_bytes
        prepare_next = self.overlap and (self.total_steps <= 0 or self._iteration < self.total_steps)
        timings = {"fused_s": 0.0, "reference_s": 0.0}
        pack_s = 0.0
        for p, grad, state, options in jobs:
            weight = local(p).view(-1)
            gradient = grad.reshape(-1)
            blocks = []
            initialized = bool(state)
            if not initialized:
                state["step"] = torch.tensor(0.0, device="cpu")
            for part, m, v in disk.blocks(p, initialized=initialized, write=True):
                # AdamW increments its scalar in place. Every block starts at t.
                step = state["step"].clone()
                _adamw(weight[part], gradient[part], m, v, step, options)
                if prepare_next:
                    begin = perf_counter()
                    block = {"step": step, "exp_avg": m, "exp_avg_sq": v}
                    blocks.extend(self._pack(weight[part], block, options, timings))
                    pack_s += perf_counter() - begin
            state["step"].add_(1)
            if prepare_next:
                self._next_candidates[p] = (options, blocks)
        return {
            "ssd_read_bytes": disk.read_bytes - before_read,
            "ssd_write_bytes": disk.write_bytes - before_write,
            "ssd_file_bytes": disk.size,
            "retained_bytes": disk.retained,
            "ssd_buffer_bytes": disk.block_bytes * len(disk.buffers),
            "next_pack_s": pack_s,
            "next_candidates": sum(b.indices.numel() for _, blocks in self._next_candidates.values() for b in blocks),
        }

    @torch.no_grad()
    def _update_master(self, jobs):
        """Run one dense AdamW update per shard with no collectives or scheduler reads."""
        start = perf_counter()
        stats = {}
        if self._ssd:
            stats = self._stream_update(jobs)
        else:
            for p, grad, state, options in jobs:
                if not state:
                    state["step"] = torch.tensor(0.0, device="cpu")
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                _adamw(local(p), grad, local(state["exp_avg"]), local(state["exp_avg_sq"]), state["step"], options)
        updated = perf_counter()
        if self.verify and self.overlap:
            for p, snapshot in self._policy.items():
                actual = local(p).bfloat16().view(torch.int16)
                if not torch.equal(actual, local(snapshot).view(torch.int16)):
                    raise RuntimeError(f"Published BF16 differs from full AdamW at update {self._iteration}")
        return {
            **stats,
            "master_start": start,
            "master_end": updated,
            "master_s": updated - start,
            "verify_s": perf_counter() - updated,
        }

    def wait_for_master(self):
        """Propagate background failures before reusing the model or checkpointing."""
        if self._update is not None:
            start = perf_counter()
            self._stats["master_wait_start"] = start
            self._stats["master_pending"] = not self._update.done()
            self._stats.update(self._update.result())
            self._stats["master_wait_s"] = perf_counter() - start
            self._update = None
        if self._stats:
            print("policy_release", json.dumps({"update": self._iteration, **self._stats}), flush=True)
            self._stats = {}

    def state_dict(self):
        """Materialize dense moments only for an explicit optimizer checkpoint."""
        if not self._ssd:
            return super().state_dict()
        self.wait_for_master()
        if self._preparation is not None:
            self._preparation.result()
        saved = super().state_dict()
        for group, ids in zip(self.param_groups, saved["param_groups"], strict=True):
            for p, key in zip(group["params"], ids["params"], strict=True):
                if not self.state.get(p):
                    continue
                avg = torch.empty_like(p)
                sq = torch.empty_like(p)
                for part, m, v in self._ssd.blocks(p, initialized=True, write=False):
                    local(avg).view(-1)[part].copy_(m)
                    local(sq).view(-1)[part].copy_(v)
                saved["state"][key] = {"step": self.state[p]["step"].clone(), "exp_avg": avg, "exp_avg_sq": sq}
        return saved

    def load_state_dict(self, state_dict):
        self.reset_policy()
        super().load_state_dict(state_dict)
        if self._ssd:
            self._iteration = max((int(v["step"].item()) for v in self.state.values() if v), default=0)
            for p, state in self.state.items():
                if state:
                    avg = local(state.pop("exp_avg")).view(-1)
                    sq = local(state.pop("exp_avg_sq")).view(-1)
                    for part, m, v in self._ssd.blocks(p, initialized=False, write=True):
                        m.copy_(avg[part])
                        v.copy_(sq[part])

    def reset_policy(self):
        """Drop derived data before checkpoint restore."""
        if self._preparation is not None and self._preparation.cancel():
            self._preparation = None
        self.wait_for_master()
        if self._preparation is not None:
            self._preparation.result()
            self._preparation = None
        if self.peer is not None:
            self.peer.clear()
        self._next_candidates.clear()
        self._policy.clear()
        self._export = None

    def close(self):
        """Drain the final update and release staging storage."""
        try:
            self.reset_policy()
        finally:
            self._worker.shutdown(wait=True)
            if self._ssd:
                self._ssd.close()
