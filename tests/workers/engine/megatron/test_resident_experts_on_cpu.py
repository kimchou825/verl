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
    CombinePeerRows,
    PermuteRows,
    ResidentExperts,
    destinations,
    inverse_order,
    migration_plan,
    physical_routes,
    solve,
    static_placement,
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
        block.bucket = None
        block.group = dist.group.WORLD
        block.any_active, block.active_rows = True, 1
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


def check_packed_gradients(rank):
    """Check peer ordering, bank reuse, reconfiguration and a partial bucket."""
    owner = ResidentExperts.__new__(ResidentExperts)
    owner.training = False
    owner.overlap = True
    owner.device_module = torch.cpu
    owner.stream = torch.cpu.Stream()
    owner.group = dist.group.WORLD
    owner.layout = None
    owner.local_replica = False
    owner.permutation = "fused"
    owner.blocks = []
    for _ in range(19):
        block = Block.__new__(Block)
        block.owner = owner
        block.bucket = None
        block.ext = SimpleNamespace(linear_fc2=torch.nn.Identity())
        block.extra = [torch.empty(shape) for shape in ((6, 4), (4, 3))]
        block.params = [[torch.empty_like(p), torch.empty_like(p)] for p in block.extra]
        for extra in block.extra:
            extra.main_grad = torch.zeros_like(extra)
        owner.blocks.append(block)
    for group, schedule in (
        (4, "ready"),
        (4, "fc2_early"),
        (4, "prev_layer"),
        (4, "split"),
        (8, "split"),
        (8, "ready"),
    ):
        owner.share_replica_gradients(group, schedule)
        owner.training = True
        for update in range(2):
            owner.stats = {"merged": 0, "buckets": 0}
            expected = {}
            for i, b in enumerate(owner.blocks):
                b.any_active, b.active_rows = True, 1
                b.remaining = 2
                # Some layers return two replicas to one rank, leaving the other empty.
                peers = [(i + update) % 2, (i // 2 + update) % 2]
                b.recv = [int(r == peers[rank]) for r in range(2)]
                b.send = [int(peers[r] == rank) for r in range(2)]
                b.src = [(i + r) % 2 for r in range(2) if b.send[r]]
                for projection, params in enumerate(b.params):
                    for j, param in enumerate(params):
                        param.main_grad = torch.zeros_like(param)
                        expected[i, projection, j] = 0
            for bucket in owner.buckets:
                bucket.configure()
            for micro in range(2):
                for i in reversed(range(len(owner.blocks))):
                    b = owner.blocks[i]
                    if b.entry_bucket is not None:
                        b.entry_bucket.enter_previous(None)
                    for projection, p in enumerate(b.extra):
                        assert not torch.count_nonzero(p.main_grad)
                        value = i * 100 + projection * 10 + micro * 2 + 1
                        p.main_grad.add_(value + rank)
                        for r in range(2):
                            if b.send[r]:
                                expected[i, projection, (i + r) % 2] += value + r
                    x = torch.ones(1, requires_grad=True)
                    b.ext.linear_fc2(x).sum().backward()
                    b.ready(None)
                assert owner.inflight is None and owner.deferred is None
                for (i, projection, j), number in expected.items():
                    g = owner.blocks[i].params[projection][j].main_grad
                    torch.testing.assert_close(g, torch.full_like(g, number), rtol=0, atol=0)
            assert owner.stats == {"merged": 38, "buckets": 2 * len(owner.buckets)}
        owner.training = False
    owner.share_replica_gradients()
    assert all(b.bucket is None for b in owner.blocks)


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
        affinity=False,
        permutation="fused",
        masters=dict(zip(params, main, strict=True)),
        state=local_opt.state,
        stats={"merged": 0},
    )
    for step in range(1, 12):
        if step == 1 or step == 10:
            layout = np.array([[2, 0, 1], [1, 3, 2]]) if step == 1 else np.array([[1, 0, 3], [2, 3, 0]])
            b.migrate(layout[:, :-1])
            b.configure(layout)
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
    check_primary_placement(b, logical, main, local_opt, ref, ref_opt, rank)
    check_shared_gradients(rank, False)
    check_shared_gradients(rank, True)
    check_packed_gradients(rank)
    dist.destroy_process_group()


def check_primary_placement(block, logical, main, optimizer, ref, ref_opt, rank):
    """A no-copy layout moves BF16, masters and moments once, including across a save."""
    controller = ResidentExperts.__new__(ResidentExperts)
    controller.blocks = [block]
    controller.primary_only = True
    controller.balance_once = True
    controller.ep = dist.group.WORLD
    controller.size = 2
    controller.retain_placement = True
    controller.identity = logical
    controller.history = torch.zeros((1, 4), dtype=torch.long)
    block.original = block.native = None
    block.layer = SimpleNamespace()
    controller.reset()
    controller.stats = {"moved": 0}
    batch = {
        "input_ids": torch.nested.as_nested_tensor([torch.arange(5)], layout=torch.jagged),
        "routed_experts": torch.tensor([[[[3, 2]], [[3, 2]], [[3, 1]], [[2, 3]], [[0, 1]]]]),
    }
    controller.schedule(batch)
    expected = static_placement(np.array([[0, 1, 3, 4]]), 2)
    np.testing.assert_array_equal(controller.layout, expected)
    np.testing.assert_array_equal(block.slot_sources.numpy(), expected.ravel())
    names = [(f"model.layers.0.mlp.experts.{i}.up_proj.weight", i) for i in range(4)]
    actual = dict(controller.logical_weights(names))
    assert [actual[key] for key, _ in names] == expected.ravel().argsort().tolist()
    controller.schedule({})
    for i, expert in enumerate(expected[0, rank]):
        assert torch.equal(block.params[0][i], ref[expert].bfloat16())
        assert torch.equal(main[i], ref[expert])
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[main[i]][key], ref_opt.state[ref[expert]][key])
    controller.canonicalize()
    np.testing.assert_array_equal(block.current, logical)
    controller.schedule({})
    np.testing.assert_array_equal(controller.layout, expected)
    controller.canonicalize()
    controller.reset()
    controller.balance_once = False
    controller.schedule({})
    np.testing.assert_array_equal(block.current, logical)


def test_static_placement():
    for count in (32, 128, 256):
        rows = np.stack([np.arange(count), np.zeros(count, dtype=int)])
        layout = static_placement(rows, 16)
        assert layout.shape == (2, 16, count // 16)
        for ranks in layout:
            np.testing.assert_array_equal(np.sort(ranks.ravel()), np.arange(count))
        assert np.ptp(rows[0][layout[0]].sum(axis=1)) == 0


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


def test_permutation_and_gradients():
    # Two ranks, one replica per rank, with a different owner chosen for each sender.
    layout = np.array([[2, 0, 1], [1, 3, 2]])
    mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 0, 0]], dtype=torch.bool)
    for rank in range(2):
        dest = torch.tensor(destinations(layout, rank))
        scores = torch.randn(mask.shape, dtype=torch.float64, requires_grad=True)
        x = torch.randn((len(mask), 5), dtype=torch.float64, requires_grad=True)
        logical, token = mask.T.nonzero(as_tuple=True)
        order = dest[logical].argsort(stable=True)
        inv = inverse_order(order)
        torch.testing.assert_close(inv, order.argsort())
        physical, probs = physical_routes(mask, scores, dest, layout.size)
        slots, ptoken = physical.T.nonzero(as_tuple=True)
        assert torch.equal(torch.from_numpy(layout.ravel())[slots], logical[order])
        assert torch.equal(token[order], ptoken)
        y = x[token]
        outputs = []
        for a, b in (
            (y[order], scores[token, logical][order]),
            (PermuteRows.apply(y, order, inv), PermuteRows.apply(scores[token, logical], order, inv)),
            (x[ptoken], probs[ptoken, slots]),
        ):
            v = torch.zeros_like(x).index_add(0, ptoken, a * b[:, None])
            outputs.append((v, *torch.autograd.grad(v.square().sum(), (x, scores), retain_graph=True)))
        for other in outputs[1:]:
            for a, b in zip(outputs[0], other, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert inverse_order(torch.empty(0, dtype=torch.long)).numel() == 0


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


def test_compact_return_keeps_indices_only():
    ids = torch.tensor([1, 0, 1, 3, 0, 1])
    states = torch.randn(6, 12, requires_grad=True)
    reference = states.new_zeros(4, 12).index_add_(0, ids, states)
    merged = CombinePeerRows.apply(states, ids, 4)
    assert len(merged.grad_fn.saved_tensors) == 1
    assert merged.grad_fn.saved_tensors[0] is ids
    seed = torch.randn_like(reference)
    torch.testing.assert_close(merged, reference, atol=0, rtol=0)
    (got,) = torch.autograd.grad(merged, states, seed)
    (want,) = torch.autograd.grad(reference, states, seed)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


if __name__ == "__main__":
    test_compact_return_keeps_indices_only()
    test_permutation_and_gradients()
    test_repeated_replica_load()
    test_one_instance_per_rank()
    test_sparse_transfer()
    test_stable_placement()
    test_window_loads()
    test_export()
    test_static_placement()
    test_migration()
    print("Two ranks, 11 AdamW updates, migration, export and shared gradients passed.")
