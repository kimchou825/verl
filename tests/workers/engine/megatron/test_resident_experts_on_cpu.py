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

"""Check ownership, replica exchange and AdamW updates across two EP ranks."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "verl/workers/engine/megatron"))
from utils.hcc_placement import ExpertPlacementOptimizer  # noqa: E402
from utils.resident_experts import (  # noqa: E402
    Block,
    ResidentExperts,
    destinations,
    migration_plan,
    solve,
    transfers,
    window_loads,
)


def check_shared_gradients(rank, overlap):
    """Four layers reuse both projection buffers across two backward passes."""
    owner = ResidentExperts.__new__(ResidentExperts)
    owner.training = False
    owner.overlap = overlap
    owner.device_module = torch.cpu
    owner.stream = torch.cpu.Stream()
    owner.stats = {"merged": 0}
    owner.blocks = []
    for _ in range(4):
        block = Block.__new__(Block)
        block.owner = owner
        block.group = dist.group.WORLD
        block.src = [0]
        block.send = block.recv = [rank, 1 - rank]
        block.remaining = 2
        block.extra = [torch.empty(shape, dtype=torch.bfloat16) for shape in ((6, 4), (4, 3))]
        block.params = [[torch.empty_like(p)] for p in block.extra]
        for extra, (primary,) in zip(block.extra, block.params, strict=True):
            extra.main_grad = torch.zeros_like(extra, dtype=torch.float32)
            primary.main_grad = torch.zeros_like(extra.main_grad)
        owner.blocks.append(block)

    owner.share_replica_gradients()
    for projection in range(2):
        buffers = [block.extra[projection].main_grad for block in owner.blocks]
        assert buffers[0] is buffers[2] and buffers[1] is buffers[3]
        assert (buffers[0] is not buffers[1]) == overlap
    for micro in range(2):
        for layer, block in reversed(list(enumerate(owner.blocks))):
            for projection, (extra, (primary,)) in enumerate(zip(block.extra, block.params, strict=True)):
                primary.main_grad.add_(10 + rank)
                extra.main_grad.add_(100 * layer + 10 * micro + 2 * projection + rank)
            dx = torch.ones(1)
            assert block.ready(dx) is dx
            for projection, (extra, (primary,)) in enumerate(zip(block.extra, block.params, strict=True)):
                assert not torch.count_nonzero(extra.main_grad)
                # Each local primary receives the replica contribution from its peer.
                expected = sum(10 + rank + 100 * layer + 10 * m + 2 * projection + (1 - rank) for m in range(micro + 1))
                torch.testing.assert_close(
                    primary.main_grad, torch.full_like(primary.main_grad, expected), rtol=0, atol=0
                )
    assert owner.stats["merged"] == 8
    assert all(block.remaining == 0 for block in owner.blocks)


def run_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    logical = np.arange(4).reshape(2, 2)
    b = Block.__new__(Block)
    b.group = dist.group.WORLD
    b.current = logical
    ref = [torch.nn.Parameter(torch.full((3,), float(i + 1))) for i in range(4)]
    main = [torch.nn.Parameter(ref[i].detach().clone()) for i in logical[rank]]
    params = [v.detach().to(torch.bfloat16) for v in main]
    b.params = [params]
    b.extra = [torch.zeros_like(params[0])]
    ref_opt = torch.optim.AdamW(ref, lr=0.01)
    local_opt = torch.optim.AdamW(main, lr=0.01)
    b.owner = SimpleNamespace(
        device_module=torch.cuda,
        masters=dict(zip(params, main, strict=True)),
        state=local_opt.state,
        stats={"merged": 0},
    )
    for step in range(1, 12):
        if step == 1 or step == 10:
            layout = np.array([[2, 0, 1], [1, 3, 2]]) if step == 1 else np.array([[1, 0, 3], [2, 3, 0]])
            b.migrate(layout[:, :-1])
            b.src, b.send, b.recv, _ = transfers(b.current, layout[:, -1:], rank)
            np.testing.assert_array_equal(layout.ravel()[destinations(layout, rank)], np.arange(4))
        with patch("torch.cuda.current_stream"):
            b.refresh()
        for e, p in zip(layout[rank], [*params, *b.extra], strict=True):
            torch.testing.assert_close(p, ref[e].detach().bfloat16(), rtol=0, atol=0)
            p.main_grad = torch.full((3,), float((step + 1) * (e + 1) + rank))
        b.merge()
        for e, w in enumerate(ref):
            w.grad = torch.full((3,), sum(float((step + 1) * (e + 1) + r) for r in range(2) if e in layout[r]))
        for p, w in zip(params, main, strict=True):
            w.grad = p.main_grad
        ref_opt.step()
        local_opt.step()
        for e, p, w in zip(b.current[rank], params, main, strict=True):
            p.copy_(w.detach())
            torch.testing.assert_close(w, ref[e], rtol=0, atol=0)
            for key in ["exp_avg", "exp_avg_sq"]:
                torch.testing.assert_close(local_opt.state[w][key], ref_opt.state[ref[e]][key], rtol=0, atol=0)
    assert b.owner.stats["merged"] == 11
    b.migrate(logical)
    for e, w in zip(logical[rank], main, strict=True):
        torch.testing.assert_close(w, ref[e], rtol=0, atol=0)
    check_shared_gradients(rank, False)
    check_shared_gradients(rank, True)
    dist.destroy_process_group()


def test_migration():
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(run_rank, args=(folder + "/rdzv",), nprocs=2)


def test_repeated_replica_load():
    planner = ExpertPlacementOptimizer(8, 1, 0, replica_expert=2)
    planner.get_expert_load({0: 60000, 1: 12000})
    planner.add_replica_experts()
    assert planner.replica_counts[0] == 3
    assert planner.expert_load[0] == 20000


def test_one_instance_per_rank():
    # One expert receives every token. The other seven routes span 127 experts.
    planner = ExpertPlacementOptimizer(128, 1, 0, replica_expert=8)
    planner.get_expert_load({0: 127, **dict.fromkeys(range(1, 128), 7)})
    layout = planner.solve_with_coactivation_constraint()
    assert planner.replica_counts[0] == 8
    assert all(len(row) == len(set(row)) == 17 and 0 in row for row in layout)


def test_stable_placement():
    loads = [[120, 105, 86, 72, 54, 30, 22, 20, 19, 11, 8, 5, 4, 3, 2, 1]]
    first = solve(loads, 4)
    second = solve([loads[0][3:] + loads[0][:3]], 4, first)
    before, after = first[0, :, :-1], second[0, :, :-1]
    assert sorted(after.ravel()) == list(range(16))
    assert all(len(set(row)) == len(row) for row in second[0])
    for rank in range(4):
        for slot, expert in enumerate(before[rank]):
            if expert in after[rank]:
                assert after[rank, slot] == expert


def test_sparse_transfer():
    before = np.arange(12).reshape(3, 4)
    target = before.copy()
    target[0, 2], target[1, 1] = before[1, 1], before[0, 2]
    for rank, slot, peer in [(0, 2, 1), (1, 1, 0), (2, None, None)]:
        src, send, recv, order, moved = migration_plan(before, target, rank)
        assert moved == 2
        assert src == order == ([] if slot is None else [slot])
        assert send == recv == [int(i == peer) for i in range(3)]


def test_window_loads():
    # First update, remaining nine updates in the first period, and the next whole period.
    row = torch.tensor([[1, 9, 0, 11]])
    for steps in (1, 9, 10):
        assert window_loads(row * 2 * steps, 2, steps) == row.tolist()
    # An expert chosen once in a window still contributes to the mean.
    assert window_loads(row * 2, 2, 10) == [[0.1, 0.9, 0, 1.1]]


def test_export():
    controller = ResidentExperts.__new__(ResidentExperts)
    controller.blocks = [None]
    controller.layout = np.array([[[2, 0, 1], [1, 3, 2]]])
    names = [(f"model.layers.0.mlp.experts.{i}.up_proj.weight", i) for i in range(4)]
    exported = dict(controller.logical_weights(names))
    assert [exported[name] for name, _ in names] == [1, 2, 0, 3]


if __name__ == "__main__":
    test_repeated_replica_load()
    test_one_instance_per_rank()
    test_sparse_transfer()
    test_stable_placement()
    test_window_loads()
    test_export()
    test_migration()
    print("Two ranks, 11 AdamW updates, migration, export and shared gradients passed.")
