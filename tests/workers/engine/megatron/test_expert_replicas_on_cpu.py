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

"""Two-rank comparison with one unsharded copy of every expert."""

import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as comm
import torch.multiprocessing as mp
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "verl/workers/engine/megatron/utils"))
sys.path.insert(0, str(ROOT / "verl/workers/rollout/vllm/utils"))
from expert_reload import expand_fused_experts  # noqa: E402
from expert_replicas import Placement, Replica, balance, route_load  # noqa: E402


def expert(x, p, w):
    gate, up = F.linear(x, w[0]).chunk(2, -1)
    return F.linear((F.silu(gate) * up * p[:, None]).to(x.dtype), w[1])


def exchange(x, send, recv):
    return comm.all_to_all_single(x.contiguous(), recv, send, dist.group.WORLD)


def dispatch(x, probs, mask, local, replica):
    physical, scores = replica.route(mask, probs)
    assert torch.equal(physical.sum(1), mask.sum(1))
    assert torch.equal(scores.sum(1), probs.sum(1))
    assert physical[:, 2::3].any()
    slots, rows = physical.T.nonzero(as_tuple=True)
    counts = physical.sum(0)
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts)
    send = counts.reshape(2, 3).sum(1).tolist()
    recv = received.reshape(2, 3).sum(1).tolist()
    packed = torch.cat((x[rows], scores[rows, slots, None]), dim=1)
    inputs = exchange(packed, send, recv)
    chunks = inputs.split(received.tolist())
    outputs = []
    for index, chunk in enumerate(chunks):
        z, p = chunk[:, :-1], chunk[:, -1]
        slot = index % 3
        outputs.append(expert(z, p, local[slot]) if slot < 2 else replica.compute(z, p))
    returned = exchange(torch.cat(outputs), recv, send)
    return torch.zeros_like(x).index_add(0, rows, returned)


def compare(rank, path, dtype):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    torch.manual_seed(17)
    ref = [[torch.nn.Parameter(torch.randn(*s, dtype=dtype) / 4) for s in [(12, 4), (4, 6)]] for _ in range(4)]
    local = [[torch.nn.Parameter(w.detach().clone()) for w in pair] for pair in ref[rank * 2 : rank * 2 + 2]]
    opts = [torch.optim.AdamW([w for pair in model for w in pair], lr=0.01) for model in (ref, local)]
    errors = dict(output=0, input_grad=0, router_grad=0, weight_grad=0, updated=0, moments=0)

    def check(name, a, b):
        errors[name] = max(errors[name], (a - b).abs().max().item())
        tol = {torch.float64: 1e-11, torch.float32: 1e-5, torch.bfloat16: torch.finfo(torch.bfloat16).eps}[dtype]
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)

    for step in range(3):
        for opt in opts:
            opt.zero_grad()
        ids = torch.tensor([[0, 1]] * 6 + [[0, 2], [1, 3]]) if step != 2 else torch.tensor([[2, 3]] * 7 + [[1, 2]])
        loads = route_load(ids[:, None, :], 4, dist.group.WORLD)
        plan = Placement([2, 0], [1, 1], [2, 2]) if step == 0 else balance(loads[0], 2)
        replica = Replica(plan, 2, dist.group.WORLD, "cpu")
        for w in local[replica.local]:
            w.main_grad = torch.zeros_like(w, dtype=torch.float32 if dtype == torch.bfloat16 else dtype)
        replica.prepare(*local[replica.local])
        for _ in range(2):
            full_x = torch.randn(16, 4, dtype=dtype, requires_grad=True)
            full_p = torch.randn(16, 2, dtype=dtype, requires_grad=True)
            full_ids = ids.repeat(2, 1)
            expected = torch.zeros_like(full_x)
            for i, weights in enumerate(ref):
                rows, col = (full_ids == i).nonzero(as_tuple=True)
                expected = expected.index_add(0, rows, expert(full_x[rows], full_p[rows, col], weights))
            expected.square().sum().backward()
            sl = slice(rank * 8, rank * 8 + 8)
            x = full_x.detach()[sl].requires_grad_()
            p = full_p.detach()[sl].requires_grad_()
            probs = torch.zeros(8, 4, dtype=dtype).scatter(1, ids, p)
            mask = torch.zeros_like(probs, dtype=torch.bool).scatter(1, ids, True)
            actual = dispatch(x, probs, mask, local, replica)
            actual.square().sum().backward()
            check("output", actual, expected[sl])
            check("input_grad", x.grad, full_x.grad[sl])
            check("router_grad", p.grad, full_p.grad[sl])
        for w in local[replica.local]:
            w.main_grad.copy_(w.grad)
        replica.merge()
        for w in local[replica.local]:
            w.grad.copy_(w.main_grad)
        pairs = [(a, b) for j in range(2) for a, b in zip(local[j], ref[rank * 2 + j], strict=True)]
        for a, b in pairs:
            check("weight_grad", a.grad, b.grad)
        for opt in opts:
            opt.step()
        for a, b in pairs:
            check("updated", a, b)
            for key in ("exp_avg", "exp_avg_sq"):
                check("moments", opts[1].state[a][key], opts[0].state[b][key])
    print(dtype, rank, errors, flush=True)
    dist.destroy_process_group()


def test_replicas():
    for dtype in [torch.float64, torch.float32, torch.bfloat16]:
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(compare, args=(str(Path(tmp) / "init"), dtype), nprocs=2)


def test_fused():
    from types import SimpleNamespace

    model = SimpleNamespace(num_logical_experts=4, num_redundant_experts=2)
    w = torch.arange(24).reshape(4, 2, 3)
    weights = [("mlp.experts.gate_up_proj", w), ("mlp.experts.down_proj.weight", w), ("mlp.gate.weight", w)]
    a, b, gate = list(expand_fused_experts(weights, model))
    assert torch.equal(a[1], w[[0, 1, 2, 3, 0, 1]])
    assert torch.equal(b[1], a[1])
    assert gate[1] is w


if __name__ == "__main__":
    test_fused()
    test_replicas()
