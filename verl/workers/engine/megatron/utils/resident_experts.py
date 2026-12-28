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

"""Persistent expert placement for R3 training with EP=world and expert TP=1."""

import copy

import numpy as np
import torch
import torch.distributed as dist

from .hcc_placement import ExpertPlacementOptimizer


def solve(loads, size, previous=None):
    result = []
    for layer, counts in enumerate(loads):
        planner = ExpertPlacementOptimizer(len(counts), 1, layer, replica_expert=size)
        planner.npus_per_node = size
        planner.get_expert_load({i: n for i, n in enumerate(counts) if n})
        old = None if previous is None else previous[layer, :, :-1].tolist()
        result.append(planner.solve_with_coactivation_constraint(old))
    return np.array(result, dtype=np.int64)


def plan_retained(loads, size, previous, tolerance=0.05):
    """Keep placements whose projected busiest rank is within tolerance of the mean."""

    def estimate(counts, slots):
        copies = np.bincount(slots.ravel(), minlength=len(counts))
        return (counts[slots] / copies[slots]).sum(axis=1).max()

    result = []
    identity = list(range(len(loads[0])))
    width = len(identity) // size
    initial = [identity[i : i + width] for i in range(0, len(identity), width)]
    for layer, counts in enumerate(loads):
        weights = np.asarray(counts, dtype=np.float64)
        prior = previous[layer] if previous is not None else None
        if prior is not None:
            peak = estimate(weights, prior)
            if peak <= (1 + tolerance) * weights.sum() / size:
                result.append(prior)
                continue
        planner = ExpertPlacementOptimizer(len(counts), 1, layer, replica_expert=size)
        planner.npus_per_node = size
        planner.get_expert_load({i: n for i, n in enumerate(counts) if n})
        old = initial if prior is None else prior[:, :-1].tolist()
        candidate = np.asarray(planner.solve_with_coactivation_constraint(old), dtype=np.int64)
        if prior is not None and estimate(weights, candidate) >= peak:
            candidate = prior
        result.append(candidate)
    return np.stack(result)


def grouped_transfers(blocks, targets, rank):
    """Match outgoing and incoming expert slots by peer, then layer and destination slot."""
    size, width = targets.shape[1:]
    before = np.stack([b.current for b in blocks])
    prev = np.argsort(before.reshape(len(blocks), -1), axis=1)
    origin = np.take_along_axis(prev, targets.reshape(len(blocks), -1), axis=1).reshape(targets.shape)
    changed = before != targets
    outgoing = changed & (origin // width == rank)
    send = outgoing.sum(axis=(0, 2)).tolist()
    peer, layer, slot = np.nonzero(outgoing.transpose(1, 0, 2))
    source = list(zip(layer.tolist(), (origin[layer, peer, slot] % width).tolist(), strict=True))
    layer, slot = np.nonzero(changed[:, rank, :])
    owners = origin[layer, rank, slot] // width
    recv = np.bincount(owners, minlength=size).tolist()
    order = np.argsort(owners, kind="stable")
    dest = list(zip(layer[order].tolist(), slot[order].tolist(), strict=True))
    moved = int((origin // width != np.arange(size)[None, :, None]).sum())
    return source, send, recv, dest, moved


def window_loads(counts, tp_size, steps):
    """Mean assignments per update. TP ranks receive identical R3 targets."""
    return (counts.to(torch.float64) / (tp_size * steps)).tolist()


def transfers(before, targets, rank):
    """List source and destination slots in the same peer-major order for all-to-all."""
    size, width = before.shape
    positions = np.argsort(before.ravel())[np.maximum(targets, 0)]
    active = targets >= 0
    sending = active & (positions // width == rank)
    source = (positions[sending] % width).tolist()
    send = sending.sum(axis=1).tolist()
    owners = positions[rank, active[rank]] // width
    recv = np.bincount(owners, minlength=size).tolist()
    order = np.argsort(owners, kind="stable").tolist()
    return source, send, recv, order


def migration_plan(before, target, rank):
    """Pack only changed primary slots in peer order, including local permutations."""
    size, width = before.shape
    positions = np.argsort(before.ravel())[target]
    changed = before != target
    outgoing = changed & (positions // width == rank)
    source = (positions[outgoing] % width).tolist()
    send = outgoing.sum(1).tolist()
    slots = np.flatnonzero(changed[rank])
    owners = positions[rank, slots] // width
    recv = np.bincount(owners, minlength=size).tolist()
    order = slots[np.argsort(owners, kind="stable")].tolist()
    moved = int((positions // width != np.arange(size)[:, None]).sum())
    return source, send, recv, order, moved


def destinations(layout, rank):
    slots = [[] for _ in range(layout.shape[0] * (layout.shape[1] - 1))]
    for idx, expert in enumerate(layout.flat):
        if expert >= 0:
            slots[expert].append(idx)
    return [next((s for s in group if s // layout.shape[1] == rank), group[rank % len(group)]) for group in slots]


def inverse_order(order):
    """The routed rows are unique even when several rows share a token."""
    positions = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    return torch.empty_like(order).scatter_(0, order, positions)


class PermuteRows(torch.autograd.Function):
    """For a row permutation the transpose is a gather by its inverse."""

    @staticmethod
    def forward(ctx, values, order, inverse):
        ctx.save_for_backward(inverse)
        return values.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


def physical_routes(mask, probs, dest, slots):
    """Place the mask and scores in the same slots before Megatron groups tokens."""
    shape = (mask.size(0), slots)
    return mask.new_zeros(shape).index_copy_(1, dest, mask), probs.new_zeros(shape).index_copy_(1, dest, probs)


class ReplicaLinear(torch.autograd.Function):
    """Write this replica's weight gradient into its current FP32 merge slot."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = grad @ weight
        weight.main_grad.add_(torch.mm(grad.T, x, out_dtype=torch.float32))
        return dx, None


class ReplicaRefreshBuffer:
    """Receive staging area reused after the compute stream has copied out its weights."""

    def __init__(self, params, capacity):
        self.weights = [p.new_empty((capacity, *p.shape)) for p in params]
        self.released = None


class ReplicaRefreshBucket:
    """Prefetch adjacent layers in peer-major, then layer-major, order."""

    def __init__(self, blocks, buffer):
        self.blocks = blocks
        self.owner = blocks[0].owner
        self.buffer = buffer
        self.next = None
        blocks[0].refresh_bucket = self

    def configure(self):
        self.send = np.sum([b.send for b in self.blocks], axis=0).tolist()
        self.recv = np.sum([b.recv for b in self.blocks], axis=0).tolist()
        self.any_active = any(b.any_active for b in self.blocks)
        outgoing = []
        incoming = []
        for layer, block in enumerate(self.blocks):
            for peer, index in zip(np.flatnonzero(block.send), block.src, strict=True):
                outgoing.append((peer, layer, index))
            if block.active_rows:
                incoming.append((block.recv.index(1), layer))
        outgoing.sort()
        incoming.sort()
        self.sources = [[self.blocks[layer].params[proj][index] for _, layer, index in outgoing] for proj in range(2)]
        self.targets = [[self.blocks[layer].extra[proj] for _, layer in incoming] for proj in range(2)]

    @torch.no_grad()
    def refresh(self):
        stream = self.owner.device_module.current_stream()
        if self.buffer.released is not None:
            stream.wait_event(self.buffer.released)
            self.buffer.released = None
        if self.any_active:
            for buf, params in zip(self.buffer.weights, self.sources, strict=True):
                packed = torch.stack(params) if params else buf.new_empty((0, *buf.shape[1:]))
                received = buf[: sum(self.recv)]
                dist.all_to_all_single(received, packed, self.recv, self.send, group=self.owner.group)
        self.blocks[0].pending = stream.record_event()

    @torch.no_grad()
    def consume(self):
        # Backward reads the persistent Parameters after these two banks have
        # already been reused. Keep their storage and main_grad views intact.
        for buf, params in zip(self.buffer.weights, self.targets, strict=True):
            if params:
                torch._foreach_copy_(params, buf[: len(params)].unbind())
        self.buffer.released = self.owner.device_module.current_stream().record_event()


class ReplicaGradBucket:
    """One group of adjacent layers sharing a pair of peer-ordered send tensors."""

    def __init__(self, blocks, buffers, schedule, previous):
        self.blocks = blocks
        self.owner = blocks[0].owner
        self.send_buffers = [buffer[: len(blocks)] for buffer in buffers]
        self.ready_count = 0
        self.work = [None, None]
        self.early_fc2 = schedule in ("fc2_early", "split")
        self.defer = previous is not None and schedule in ("prev_layer", "split")
        self.fc2_hook = None
        for index, block in enumerate(blocks):
            block.bucket = self
            self.bind(block, index)
        if self.early_fc2 and self.owner.permutation != "fused_split":
            self.fc2_hook = blocks[0].ext.linear_fc2.register_forward_pre_hook(self.watch_fc2)
        if self.defer:
            previous.entry_bucket = self

    def bind(self, block, slot):
        for param, buffer in zip(block.extra, self.send_buffers, strict=True):
            if param.shape != buffer.shape[1:]:
                raise ValueError("Packed replica gradients require identical expert shapes")
            param.main_grad = buffer[slot]

    def configure(self):
        # Active rows are packed by peer and then layer. Inactive layers keep a
        # private row in this bucket but never send it over the network.
        self.send = np.sum([b.recv for b in self.blocks], axis=0).tolist()
        self.recv = np.sum([b.send for b in self.blocks], axis=0).tolist()
        self.active_rows = sum(self.send)
        self.any_active = any(b.any_active for b in self.blocks)
        for slot, block in enumerate(
            sorted(self.blocks, key=lambda b: b.recv.index(1) if 1 in b.recv else len(b.recv))
        ):
            self.bind(block, slot)
        entries = []
        for layer, block in enumerate(self.blocks):
            for peer, index in zip(np.flatnonzero(block.send), block.src, strict=True):
                entries.append((peer, layer, index))
        self.targets = [(self.blocks[layer], index) for _, layer, index in sorted(entries)]

    @torch.no_grad()
    def launch(self, projection):
        if not self.any_active:
            self.work[projection] = (None, ())
            return
        send = self.send_buffers[projection][: self.active_rows]
        receive = send.new_empty((len(self.targets), *send.shape[1:]))
        handle = dist.all_to_all_single(receive, send, self.recv, self.send, group=self.owner.group, async_op=True)
        self.work[projection] = (handle, receive)

    @torch.no_grad()
    def finish(self):
        for projection, (handle, receive) in enumerate(self.work):
            if handle is None:
                continue
            handle.wait()
            # Multiple peers may return gradients to the same primary. Preserve
            # the synchronous implementation's order within each layer.
            for (block, index), row in zip(self.targets, receive.unbind(), strict=True):
                block.params[projection][index].main_grad.add_(row)
            self.send_buffers[projection].zero_()
        self.work = [None, None]
        self.owner.stats["merged"] += len(self.blocks)
        self.owner.stats["buckets"] += 1

    def watch_fc2(self, module, inputs):
        if self.owner.training and inputs[0].requires_grad:
            inputs[0].register_hook(self.fc2_ready)

    def fc2_ready(self, grad):
        # This is the last FC2 in backward order. FC1 of this layer is still computing.
        if self.ready_count != len(self.blocks) - 1:
            raise RuntimeError("Unexpected backward order for packed replica gradients")
        self.drain()
        owner = self.owner
        owner.stream.wait_stream(owner.device_module.current_stream())
        with owner.device_module.stream(owner.stream):
            self.launch(1)
        return grad

    def drain(self):
        owner = self.owner
        if owner.inflight is not None:
            with owner.device_module.stream(owner.stream):
                owner.inflight.finish()
            owner.device_module.current_stream().wait_stream(owner.stream)
            owner.inflight = None

    def submit(self):
        owner = self.owner
        owner.stream.wait_stream(owner.device_module.current_stream())
        with owner.device_module.stream(owner.stream):
            self.launch(0)
            if not self.early_fc2:
                self.launch(1)
        owner.inflight = self

    def enter_previous(self, grad):
        if self.owner.deferred is not self:
            raise RuntimeError("Previous layer reached before its replica bucket was ready")
        self.owner.deferred = None
        self.submit()
        return grad

    def ready(self):
        self.ready_count += 1
        if self.ready_count != len(self.blocks):
            return
        self.ready_count = 0
        owner = self.owner
        if not self.early_fc2:
            self.drain()
        elif self.work[1] is None:
            raise RuntimeError("Early FC2 exchange requires separate FC2 backward execution")
        if self.defer:
            owner.deferred = self
        else:
            self.submit()
        # No earlier expert layer exists at the bottom of a microbatch.
        if self.blocks[0] is owner.blocks[0]:
            self.drain()


class CheckpointedExperts(torch.nn.Module):
    """Checkpoint the local expansion and both grouped projections, keeping collectives outside."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.experts = block.ext

    def forward(self, rows, counts, scores):
        from megatron.core import tensor_parallel

        # Each microbatch needs its own row order. The dispatcher releases its
        # copy at combine time and will be reused before backward.
        order = self.block.dispatcher.output_group

        def run(compact, probabilities):
            expanded = compact.index_select(0, order)
            if expanded.requires_grad and self.block.ready is not None:
                expanded.register_hook(self.block.ready)
            values, bias = self.experts(expanded, counts, probabilities)
            assert bias is None
            return values

        return tensor_parallel.checkpoint(run, False, rows, scores), None


def static_placement(counts, size):
    """Greedily balance the first R3 batch while keeping equal numbers of primary slots."""
    layers, experts = counts.shape
    if experts % size:
        raise ValueError("The number of experts must be divisible by EP")
    width = experts // size
    layout = np.empty((layers, size, width), dtype=np.int64)
    for layer, row in enumerate(counts):
        loads = np.zeros(size, dtype=np.int64)
        used = np.zeros(size, dtype=np.int64)
        for expert in np.argsort(-row, kind="stable"):
            rank = loads.argmin()
            layout[layer, rank, used[rank]] = expert
            used[rank] += 1
            loads[rank] += row[expert]
            if used[rank] == width:
                loads[rank] = np.iinfo(np.int64).max
    return layout


class Block:
    def __init__(self, layer, pg, dispatcher, width, controller):
        self.layer, self.native = layer, layer.experts
        self.dispatcher, self.original = dispatcher, layer.token_dispatcher
        dispatcher.block = self
        self.owner = controller
        self.group = controller.group
        self.ext = self.native
        if controller.primary_only:
            self.affinity_map = None
            self.ready = None
        else:
            self.ext = layer.submodules.experts(width + 1, layer.config, pg_collection=pg, name=None)
        self.params = []
        self.extra = []
        for kind in ("linear_fc1", "linear_fc2"):
            old, new = getattr(self.native, kind), getattr(self.ext, kind)
            params = [getattr(old, f"weight{i}") for i in range(width)]
            self.params.append(params)
            if controller.primary_only:
                continue
            for i, p in enumerate(params):
                setattr(new, f"weight{i}", p)
            extra = getattr(new, f"weight{width}")
            extra.main_grad = torch.zeros_like(extra, dtype=params[0].main_grad.dtype)
            self.extra.append(extra)
        self.checkpointed = CheckpointedExperts(self) if controller.checkpoint_experts else None
        self.current = controller.identity
        self.pending = None
        self.refresh_bucket = None
        self.next = None
        self.bucket = None
        self.entry_bucket = None

    def replica_forward(self, x, probs):
        from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

        cfg = self.layer.config
        first, second = self.extra
        h = ReplicaLinear.apply(x, first)
        if cfg.bias_activation_fusion:
            h = weighted_bias_swiglu_impl(h, None, probs[:, None], cfg.activation_func_fp8_input_store)
        else:
            gate, up = h.chunk(2, dim=-1)
            h = (cfg.activation_func(gate) * up * probs[:, None]).to(h.dtype)
        if h.requires_grad and self.bucket and self.bucket.early_fc2 and self.bucket.blocks[0] is self:
            h.register_hook(self.bucket.fc2_ready)
        return ReplicaLinear.apply(h, second)

    @torch.no_grad()
    def migrate(self, target):
        if np.array_equal(self.current, target):
            return 0
        old = self.current
        source, send, recv, order, moved = migration_plan(old, target, self.group.rank())
        # Each model parameter is wholly owned by one EP rank (expert DP = 1).
        for params in self.params:
            banks = [params]
            masters = [self.owner.masters[p] for p in params]
            banks.append(masters)
            state = self.owner.state
            if state.get(masters[0]):
                for key in ("exp_avg", "exp_avg_sq"):
                    banks.append([state[p][key] for p in masters])
            for bank in banks:
                packed = torch.stack([bank[i] for i in source]) if source else bank[0].new_empty((0, *bank[0].shape))
                received = torch.empty_like(packed)
                dist.all_to_all_single(received, packed, recv, send, group=self.group)
                for x, i in zip(received.unbind(), order, strict=True):
                    bank[i].copy_(x)
        self.current = target
        return moved

    def configure(self, layout):
        self.src, self.send, self.recv, _ = transfers(self.current, layout[:, -1:], self.group.rank())
        self.any_active = bool((layout[:, -1] >= 0).any())
        self.active_rows = sum(self.recv)
        dest = destinations(layout, self.group.rank())
        self.dest = torch.tensor(dest, device=self.extra[0].device)
        if self.owner.affinity:
            # The kernels can read every column. Unassigned slots have zero
            # quota and are never a destination; use a valid lookup index there.
            ids = np.ascontiguousarray(np.maximum(layout.ravel(), 0), dtype=np.int32)
            owner = np.array([destinations(layout, r) for r in range(len(layout))], dtype=np.int32)
            self.affinity_map = tuple(torch.as_tensor(a, device=self.dest.device) for a in (ids, owner))
        if self.owner.permutation in ("fused", "fused_split"):
            logical = np.full(layout.size, -1, dtype=np.int32)
            logical[dest] = np.arange(len(dest))
            self.slot_sources = torch.as_tensor(logical, device=self.dest.device)

    @torch.no_grad()
    def refresh(self):
        for params, extra in zip(self.params, self.extra, strict=True):
            if not self.any_active:
                break
            packed = torch.stack([params[i] for i in self.src]) if self.src else extra.new_empty((0, *extra.shape))
            dist.all_to_all_single(
                extra.unsqueeze(0)[: self.active_rows], packed, self.recv, self.send, group=self.group
            )
        self.pending = self.owner.device_module.current_stream().record_event()

    def begin_layer(self):
        if self.pending is not None:
            self.owner.device_module.current_stream().wait_event(self.pending)
            self.pending = None
            if self.refresh_bucket is not None:
                self.refresh_bucket.consume()
                if self.refresh_bucket.next is not None:
                    with self.owner.device_module.stream(self.owner.stream):
                        self.refresh_bucket.next.refresh()
            elif self.next is not None and self.owner.overlap:
                with self.owner.device_module.stream(self.owner.stream):
                    self.next.refresh()

    @torch.no_grad()
    def merge(self):
        for params, extra in zip(self.params, self.extra, strict=True):
            if not self.any_active:
                break
            grad = extra.main_grad
            received = grad.new_empty((len(self.src), *grad.shape))
            dist.all_to_all_single(
                received, grad.unsqueeze(0)[: self.active_rows], self.send, self.recv, group=self.group
            )
            for index, row in zip(self.src, received.unbind(), strict=True):
                params[index].main_grad.add_(row)
        self.owner.stats["merged"] += 1

    def ready(self, grad):
        # The fused FC1 backward has written both wgrads when its input gradient arrives.
        self.remaining -= 1
        if self.bucket is not None:
            self.bucket.ready()
        elif self.owner.overlap and (self.owner.share_grad or self.remaining == 0):
            compute = self.owner.device_module.current_stream()
            if self.owner.share_grad:
                # The preceding merge can run through this layer's backward.
                # Its buffer must be clear before the following layer writes it.
                compute.wait_stream(self.owner.stream)
            self.owner.stream.wait_stream(compute)
            with self.owner.device_module.stream(self.owner.stream):
                self.merge()
                if self.owner.share_grad:
                    for param in self.extra:
                        param.main_grad.zero_()
            if self.owner.share_grad and self is self.owner.blocks[0]:
                compute.wait_stream(self.owner.stream)
        elif self.owner.share_grad:
            self.merge()
            for param in self.extra:
                param.main_grad.zero_()
        return grad


def dispatcher_type():
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    class ResidentDispatcher(MoEAlltoAllTokenDispatcher):
        def preprocess(self, mask):
            if self.block.owner.permutation in ("direct", "fused", "fused_split"):
                return super().preprocess(mask)
            physical = mask.new_zeros((mask.size(0), self.config.num_moe_experts))
            physical.index_copy_(1, self.block.dest, mask)
            return super().preprocess(physical)

        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            self.block.begin_layer()
            mode = self.block.owner.permutation
            if mode in ("direct", "fused", "fused_split"):
                if mode == "direct":
                    routing_map, probs = physical_routes(
                        routing_map, probs, self.block.dest, self.config.num_moe_experts
                    )
                else:
                    from .replica_routes import FusedRoutes

                    routing_map, probs = FusedRoutes.apply(routing_map, probs, self.block.dest, self.block.slot_sources)
                return super().dispatch_preprocess(hidden_states, routing_map, probs)
            # Accumulate top-k outputs and input gradients in logical expert order.
            x, p = super().dispatch_preprocess(hidden_states, routing_map, probs)
            counts = routing_map.sum(0)
            physical = torch.repeat_interleave(self.block.dest, counts, output_size=x.size(0))
            order = physical.argsort(stable=True)
            self.undo = inverse_order(order) if mode in ("scatter", "both") else order.argsort()
            if mode in ("gather", "both"):
                self.order = order
                return PermuteRows.apply(x, order, self.undo), PermuteRows.apply(p, order, self.undo)
            return x.index_select(0, order), p.index_select(0, order)

        def dispatch_postprocess(self, *args, **kwargs):
            x, c, p = super().dispatch_postprocess(*args, **kwargs)
            if self.block.owner.training and x.requires_grad and self.block.ready is not None:
                x.register_hook(self.block.ready)
            if self.block.owner.permutation == "fused_split":
                # The dispatcher has already synchronized the CPU expert counts.
                n = int(c[-1])
                sizes = (x.size(0) - n, n)
                x, xr = x.split(sizes)
                p, pr = p.split(sizes)
                side = self.block.owner.replica_stream
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    self.replica_output = self.block.replica_forward(xr, pr)
                c = c[:-1]
            return x, c, p

        def combine_preprocess(self, hidden_states):
            if self.block.owner.permutation == "fused_split":
                main = torch.cuda.current_stream()
                main.wait_stream(self.block.owner.replica_stream)
                self.replica_output.record_stream(main)
                hidden_states = torch.cat((hidden_states, self.replica_output), dim=0)
                self.replica_output = None
            bucket = self.block.entry_bucket
            if bucket is not None and self.block.owner.training and hidden_states.requires_grad:
                hidden_states.register_hook(bucket.enter_previous)
            return super().combine_preprocess(hidden_states)

        def combine_postprocess(self, hidden_states):
            mode = self.block.owner.permutation
            if mode in ("direct", "fused", "fused_split"):
                return super().combine_postprocess(hidden_states)
            if mode in ("gather", "both"):
                values = PermuteRows.apply(hidden_states, self.undo, self.order)
                self.order = self.undo = None
                return super().combine_postprocess(values)
            return super().combine_postprocess(hidden_states.index_select(0, self.undo))

    return ResidentDispatcher


def compact_dispatcher_type(base):
    class CompactDispatcher(base):
        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            from .replica_routes import DispatchRoutes, count_routes

            self.block.begin_layer()
            self.hidden_shape = hidden_states.shape
            self.probs = probs
            self.routing_map = routing_map
            x = hidden_states.view(-1, self.hidden_shape[-1])
            sources = self.block.slot_sources
            counts = count_routes(routing_map, sources)
            # Dropless MCore consumes column sums, and veRL's R3 patch uses the
            # total number of set bits, including rows with repeated replay IDs.
            self.tokens_per_expert = self.preprocess(counts.T)
            self.tokens_per_expert = self._maybe_dtoh_and_synchronize("before_permutation_1", self.tokens_per_expert)
            self.hidden_shape_before_permute = x.shape
            replay = getattr(self.config, "moe_enable_routing_replay", False) or getattr(
                self.config, "enable_routing_replay", False
            )
            if not (getattr(self, "_preprocess_patched", False) and replay):
                self.num_out_tokens = int(counts.sum().item())
            indices, scores = DispatchRoutes.apply(routing_map, probs, sources, counts, self.num_out_tokens)
            self.reversed_local_input_permutation_mapping = indices
            return x.index_select(0, indices), scores

    return CompactDispatcher


class CombinePeerRows(torch.autograd.Function):
    """Sum weighted outputs per peer. The backward needs only the row map."""

    @staticmethod
    def forward(ctx, states, ids, rows):
        ctx.save_for_backward(ids)
        return states.new_zeros((rows, states.shape[-1])).index_add_(0, ids, states)

    @staticmethod
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        return grad.index_select(0, ids), None, None


def affinity_dispatcher_type(base):
    from megatron.core.transformer.moe.token_dispatcher import all_to_all

    class AffinityDispatcher(base):
        x_send = x_recv = None

        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            from .replica_routes import LocalRoutes, count_routes, local_quotas

            self.block.begin_layer()
            self.hidden_shape = hidden_states.shape
            self.probs, self.routing_map = probs, routing_map
            x = hidden_states.view(-1, self.hidden_shape[-1])
            self.hidden_shape_before_permute = x.shape
            counts = count_routes(routing_map, self.block.slot_sources)
            local = counts.sum(1, dtype=torch.int32)
            old = local.new_empty((self.ep_size, self.num_experts))
            # Replace the normal dispatch metadata gather; no second collective.
            dist.all_gather_into_tensor(old, local.unsqueeze(0), group=self.ep_group)
            if self.block.affinity_map is None:
                new = old
            else:
                ids, owner = self.block.affinity_map
                new = local_quotas(old, owner, ids, self.block.owner.refill)
            rank = self.ep_group.rank()
            sizes = new[rank]
            send = sizes.view(self.ep_size, self.num_local_experts).sum(1)
            self.input_splits = send
            here = new.view(self.ep_size, self.ep_size, self.num_local_experts)[:, rank, :].contiguous()
            self.num_global_tokens_per_local_expert = here.long()
            self.output_splits = here.sum(1)
            self.output_splits_tp = self.output_splits.sum().view(1)
            self.num_out_tokens = int(local.sum().item())
            self._maybe_update_cuda_sync_point("before_ep_alltoall")
            self.tokens_per_expert = self._maybe_dtoh_and_synchronize("before_permutation_1", here.sum(0))
            if self.block.affinity_map is None:
                from .replica_routes import DispatchRoutes

                indices, scores = DispatchRoutes.apply(
                    routing_map, probs, self.block.slot_sources, counts, self.num_out_tokens
                )
            else:
                indices, scores = LocalRoutes.apply(
                    routing_map, probs, (ids, owner[rank], sizes), counts, self.num_out_tokens
                )
            self.reversed_local_input_permutation_mapping = indices
            if self.block.owner.coalesce:
                if self.block.owner.relay_group is not None:
                    from .expert_relay import relay_dispatch

                    packed, metadata, self.x_send, self.x_recv, unique_ids, self.hop_send, self.hop_recv = (
                        relay_dispatch(x, indices, scores, send, self.ep_group)
                    )
                else:
                    from .replica_routes import coalesce_dispatch

                    packed, metadata, self.x_send, self.x_recv, unique_ids = coalesce_dispatch(
                        x, indices, scores, send, self.ep_group
                    )
                if self.block.owner.combine_unique:
                    self.reversed_local_input_permutation_mapping = unique_ids
                self.x_bytes = x.shape[1] * x.element_size()
                self.meta_bytes = metadata.shape[1] * metadata.element_size()
                return packed, metadata
            self.x_send = self.x_recv = None
            return x.index_select(0, indices), scores

        def token_dispatch(self, permutated_local_input_tokens, permuted_probs):
            if self.x_send is None:
                return super().token_dispatch(permutated_local_input_tokens, permuted_probs)
            self.tokens_per_expert = self._maybe_dtoh_and_synchronize("before_ep_alltoall", self.tokens_per_expert)
            x = all_to_all(
                self.ep_group,
                permutated_local_input_tokens,
                self.x_recv,
                self.x_send,
                use_nccl_stream=self.use_nccl_stream,
            )
            # Scores and receive indices travel once per expert assignment.
            metadata = all_to_all(
                self.ep_group,
                permuted_probs,
                self.output_splits,
                self.input_splits,
                use_nccl_stream=self.use_nccl_stream,
            )
            relay = self.block.owner.relay_group
            if relay is not None:
                from .expert_relay import forwarding_rows

                self.forward_ids = forwarding_rows(metadata, len(x), int(self.hop_send.sum()))
                forwarded = all_to_all(
                    relay,
                    x.index_select(0, self.forward_ids),
                    self.hop_recv,
                    self.hop_send,
                    use_nccl_stream=self.use_nccl_stream,
                )
                x = torch.cat((x, forwarded), dim=0)
                metadata = metadata[:, :-1]
            return x, metadata

        def dispatch_postprocess(self, global_input_tokens, global_probs):
            if self.x_send is None:
                return super().dispatch_postprocess(global_input_tokens, global_probs)
            # Sort small receive indices in the native expert order, then gather
            # once. The gather backward sums dX per peer before the reverse A2A.
            row = global_probs[:, 1:].detach().clone(memory_format=torch.contiguous_format).view(torch.int32)
            order, counts, scores = super().dispatch_postprocess(row, global_probs[:, 0].contiguous())
            order = order.reshape(-1).long()
            if self.block.owner.combine_unique:
                self.output_group = order
            if self.block.checkpointed is not None and self.block.owner.training:
                return global_input_tokens, counts, scores
            x = global_input_tokens.index_select(0, order)
            # The parent saw integer indices, so the gradient hook belongs here.
            if self.block.owner.training and x.requires_grad and self.block.ready is not None:
                x.register_hook(self.block.ready)
            return x, counts, scores

        def combine_preprocess(self, hidden_states):
            if not self.block.owner.combine_unique:
                return super().combine_preprocess(hidden_states)
            bucket = self.block.entry_bucket
            if bucket is not None and self.block.owner.training and hidden_states.requires_grad:
                hidden_states.register_hook(bucket.enter_previous)
            # Expert outputs are already probability weighted. The saved input
            # indices map them to the same source/peer groups for the return.
            ids = self.output_group
            self.output_group = None
            rows = int(self.x_recv.sum())
            if self.block.owner.relay_group is not None:
                rows += int(self.hop_recv.sum())
            return CombinePeerRows.apply(hidden_states, ids, rows)

        def token_combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
            if not self.block.owner.combine_unique:
                return super().token_combine(hidden_states, async_finish, allocate_on_comm_stream)
            relay = self.block.owner.relay_group
            if relay is not None:
                # Reverse the local hop before returning each source row across hosts.
                n = int(self.x_recv.sum())
                primary, secondary = hidden_states.split((n, int(self.hop_recv.sum())))
                returned = all_to_all(
                    relay, secondary, self.hop_send, self.hop_recv, use_nccl_stream=self.use_nccl_stream
                )
                hidden_states = primary + CombinePeerRows.apply(returned, self.forward_ids, n)
                self.forward_ids = None
            return all_to_all(
                self.ep_group,
                hidden_states,
                self.x_send,
                self.x_recv,
                use_nccl_stream=self.use_nccl_stream,
            )

        def combine_postprocess(self, hidden_states):
            if not self.block.owner.low_memory:
                return super().combine_postprocess(hidden_states)
            # A row may return from multiple GPUs. Its derivative is a gather,
            # so retaining the entire source tensor for index_add is unnecessary.
            result = CombinePeerRows.apply(
                hidden_states, self.reversed_local_input_permutation_mapping, self.hidden_shape_before_permute[0]
            ).view(self.hidden_shape)
            if self.shared_experts is not None:
                result = result + self.shared_experts.get_output()
            return result

    return AffinityDispatcher


class LocalReplicaBucket(ReplicaGradBucket):
    """The same weight receives one gradient from each of the two input partitions."""

    def fc2_ready(self, grad):
        block = self.blocks[0]
        block.fc2_pending -= 1
        if block.fc2_pending:
            return grad
        return super().fc2_ready(grad)


def local_dispatcher_type(base):
    class LocalDispatcher(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.tp_size != 1 or self.config.moe_permute_fusion:
                raise ValueError("Local replica dispatch requires ETP1 and non-fused Megatron chunk sorting")
            self.local_rank = self.ep_group.rank()
            self.self_chunk = (self.local_rank + 1) * self.num_local_experts - 1
            # The normal EP exchange retains its self segment. Exclude this one chunk
            # when gathering received rows, then insert its output in the inverse sort.
            self.gather_order = [i for i in self.sort_input_by_local_experts.tolist() if i != self.self_chunk]
            self.return_order = self.restore_output_by_local_experts.tolist()

        def token_dispatch(self, permutated_local_input_tokens, permuted_probs):
            x = permutated_local_input_tokens
            block = self.block
            if block.owner.training and x.requires_grad:
                # The input gradient joins the remote path and the local view here.
                x.register_hook(block.ready)
            comm = block.owner.dispatch_stream
            compute = torch.cuda.current_stream()
            comm.wait_stream(compute)
            with torch.cuda.stream(comm):
                received, scores = super().token_dispatch(x, permuted_probs)
                x.record_stream(comm)
                permuted_probs.record_stream(comm)
            # Megatron already synchronized the CPU split metadata before dispatch.
            counts = self.num_global_tokens_per_local_expert
            n = int(counts[self.local_rank, -1])
            end = int(sum(self.input_splits[: self.local_rank + 1]))
            block.fc2_pending = 1 + int(n > 0)
            if n:
                # Retain only these rows for backward rather than the full top-k buffer.
                local_x = x.narrow(0, end - n, n).clone()
                local_p = permuted_probs.narrow(0, end - n, n).clone()
                self.local_output = block.replica_forward(local_x, local_p)
            else:
                self.local_output = x.new_empty((0, x.shape[-1]))
            compute.wait_stream(comm)
            received.record_stream(compute)
            scores.record_stream(compute)
            return received, scores

        def dispatch_postprocess(self, global_input_tokens, global_probs):
            counts = self.num_global_tokens_per_local_expert
            sizes = counts.flatten().tolist()

            def gather(tensor):
                parts = tensor.split(sizes)
                return torch.cat([parts[i] for i in self.gather_order], dim=0)

            totals = self.tokens_per_expert
            self.tokens_per_expert = None
            totals[-1] -= sizes[self.self_chunk]
            return gather(global_input_tokens), totals, gather(global_probs)

        def combine_preprocess(self, hidden_states):
            bucket = self.block.entry_bucket
            if bucket is not None and self.block.owner.training and hidden_states.requires_grad:
                hidden_states.register_hook(bucket.enter_previous)
            sizes = self.num_global_tokens_per_local_expert.T.flatten().tolist()
            sizes[self.return_order[self.self_chunk]] = 0
            parts = hidden_states.split(sizes)
            chunks = [parts[i] for i in self.return_order]
            chunks[self.self_chunk] = self.local_output
            self.local_output = None
            return torch.cat(chunks, dim=0)

    return LocalDispatcher


class ResidentExperts:
    primary_only = False
    replica_stream = None
    interval = 10
    buckets = ()
    inflight = None
    deferred = None

    def __init__(self, model, optimizer, overlap, permutation="logical"):
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        from megatron.core.utils import get_model_config

        from verl.utils.distributed.device import get_nccl_backend, get_torch_device

        cfg = get_model_config(model)
        pg = get_default_pg_collection()
        self.ep = pg.ep
        self.size = pg.ep.size()
        self.tp = pg.tp.size()
        self.share_grad = False
        self.overlap = overlap
        self.primary_only = permutation in ("numbered_relay_experts", "static_relay_experts")
        self.balance_once = permutation == "static_relay_experts"
        self.checkpoint_experts = self.primary_only or permutation == "compact_relay_experts"
        self.low_memory = self.checkpoint_experts or permutation == "compact_relay_lowmem"
        refresh_layers = {
            "compact_relay_experts": 4,
            "compact_relay_lowmem": 4,
            "compact_dynamic_refresh4": 4,
            "compact_dynamic_refresh8": 8,
            "compact_coalesce_refresh4": 4,
            "compact_coalesce_refill4": 4,
            "compact_bidirectional_refill4": 4,
            "compact_relay_refill4": 4,
        }.get(permutation, 1)
        relay = self.low_memory or permutation == "compact_relay_refill4"
        self.relay_group = None
        self.combine_unique = relay or permutation in ("compact_bidirectional", "compact_bidirectional_refill4")
        self.coalesce = self.combine_unique or permutation in (
            "compact_coalesce",
            "compact_coalesce_refresh4",
            "compact_coalesce_refill4",
        )
        self.refill = relay or permutation in (
            "compact_refill",
            "compact_coalesce_refill4",
            "compact_bidirectional_refill4",
        )
        self.dynamic_copies = not self.primary_only and (
            self.coalesce or self.refill or permutation == "compact_dynamic" or refresh_layers > 1
        )
        self.topology_aware = self.dynamic_copies or permutation == "compact_topology"
        self.affinity = self.primary_only or self.topology_aware or permutation == "compact_affinity"
        self.retain_placement = self.affinity or permutation == "compact_retained"
        compact = permutation == "compact" or self.retain_placement
        self.local_replica = permutation == "fused_local"
        if self.local_replica or compact:
            permutation = "fused"
        if permutation not in ("logical", "gather", "scatter", "both", "direct", "fused", "fused_split"):
            raise ValueError(f"Unknown replica permutation mode: {permutation}")
        self.permutation = permutation
        layers = [m for m in model.modules() if isinstance(m, MoELayer)]
        if (
            self.size != dist.get_world_size()
            or pg.expt_tp.size() != 1
            or self.size < 2
            or not cfg.moe_grouped_gemm
            or not cfg.gradient_accumulation_fusion
            or model.ddp_config.overlap_grad_reduce
            or model.ddp_config.overlap_param_gather
            or cfg.moe_token_dispatcher_type != "alltoall"
            or cfg.moe_expert_capacity_factor is not None
            or cfg.moe_shared_expert_overlap
            or cfg.add_bias_linear
            or cfg.fp8
            or cfg.fp4
            or len(layers) != cfg.num_layers
            or cfg.moe_router_padding_for_quantization
        ):
            raise ValueError("HCC requires dropless grouped experts, EP=world, ETP=1, fused wgrad and synchronous DDP")
        if self.checkpoint_experts and (
            cfg.recompute_granularity == "full"
            or any(layer.moe_layer_recompute for layer in layers)
            or cfg.overlap_dispatch_backward_with_experts_wgrad
            or cfg.delay_wgrad_compute
        ):
            raise ValueError("Local expert checkpointing requires synchronous wgrad and no outer MoE checkpoint")
        self.device_module = get_torch_device()
        self.group = dist.new_group(dist.get_process_group_ranks(pg.ep), backend=get_nccl_backend())
        self.stream = self.device_module.Stream()
        self.width = cfg.num_moe_experts // self.size
        self.identity = np.arange(cfg.num_moe_experts).reshape(self.size, self.width)
        physical = copy.copy(cfg)
        if not self.primary_only:
            physical.num_moe_experts += self.size
        local = physical.num_moe_experts // self.size
        slots = list(range(pg.ep.rank() * local, (pg.ep.rank() + 1) * local))
        dispatcher = dispatcher_type()
        if self.affinity:
            if self.size != 16 or cfg.moe_permute_fusion:
                raise ValueError("Two-node affinity requires contiguous 8+8 EP ranks and non-fused chunk sorting")
            dispatcher = affinity_dispatcher_type(dispatcher)
        elif compact:
            dispatcher = compact_dispatcher_type(dispatcher)
        if self.local_replica:
            if (
                cfg.activation_func != torch.nn.functional.silu
                or not cfg.gated_linear_unit
                or cfg.moe_apply_probs_on_input
            ):
                raise ValueError("Local replicas require SwiGLU with output weighting")
            self.dispatch_stream = torch.cuda.Stream()
            dispatcher = local_dispatcher_type(dispatcher)
        self.blocks = [Block(layer, pg, dispatcher(local, slots, physical, pg), self.width, self) for layer in layers]
        for first, second in zip(self.blocks, self.blocks[1:], strict=False):
            first.next = second
        self.masters = {}
        for opt in optimizer.chained_optimizers:
            if opt.optimizer is None:
                continue
            for model_group, master_group in zip(
                opt.model_float16_groups, opt.shard_fp32_from_float16_groups, strict=True
            ):
                for param, master in zip(model_group, master_group, strict=True):
                    self.masters[param] = master
                    if param is self.blocks[0].params[0][0]:
                        self.state = opt.optimizer.state
        if any(self.masters[p].numel() != p.numel() for b in self.blocks for group in b.params for p in group):
            raise ValueError("Expert master parameters must be local and unsharded")
        self.history = torch.zeros(
            (len(layers), cfg.num_moe_experts), dtype=torch.long, device=layers[0].experts.linear_fc1.weight0.device
        )
        self.reset()
        self.refresh_layers = 1
        self.refresh_buckets = ()
        self.set_refresh_layers(refresh_layers)
        self.set_relay(relay)
        finalize = cfg.finalize_model_grads_func

        def finish(*args, **kwargs):
            if self.training and not self.primary_only:
                if self.overlap:
                    self.device_module.current_stream().wait_stream(self.stream)
                elif not self.share_grad:
                    for b in reversed(self.blocks):
                        b.merge()
                expected = len(self.blocks) * (self.micro_count if self.share_grad else 1)
                if (
                    self.inflight is not None
                    or self.deferred is not None
                    or self.stats["merged"] != expected
                    or any(b.remaining for b in self.blocks)
                ):
                    raise RuntimeError("Incomplete expert gradient accumulation")
            if self.training:
                self.detach()
            return finalize(*args, **kwargs)

        cfg.finalize_model_grads_func = finish

    def set_relay(self, enabled):
        """Switch host-local forwarding between updates. EP ranks are contiguous within each host."""
        if enabled == (self.relay_group is not None):
            return
        if self.training or self.inflight is not None or self.deferred is not None:
            raise ValueError("Change expert forwarding only between training steps")
        if not enabled:
            dist.destroy_process_group(self.relay_group)
            self.relay_group = None
            return
        if not (self.size == 16 and self.combine_unique and self.coalesce and self.affinity):
            raise ValueError("Host relay requires bidirectional coalescing on two groups of eight EP ranks")
        from .expert_relay import relay_selector

        relay_selector()
        ranks = dist.get_process_group_ranks(self.ep)
        for offset in (0, 8):
            group = dist.new_group(ranks[offset : offset + 8], backend=dist.get_backend(self.ep))
            if self.ep.rank() // 8 == offset // 8:
                self.relay_group = group

    def set_refresh_layers(self, layers):
        """Prefetch the next group as the current group starts, once per model update."""
        if layers == self.refresh_layers:
            return
        if layers not in (1, 4, 8) or (layers > 1 and not self.overlap):
            raise ValueError("Grouped refresh requires hcc_overlap and 4 or 8 layers")
        if self.training or self.inflight is not None or self.deferred is not None:
            raise ValueError("Change refresh grouping only between training steps")
        for block in self.blocks:
            block.refresh_bucket = None
            block.pending = None
        self.refresh_buckets = ()
        self.refresh_layers = layers
        if layers == 1:
            return
        banks = [ReplicaRefreshBuffer(self.blocks[0].extra, layers) for _ in range(2)]
        self.refresh_buckets = [
            ReplicaRefreshBucket(self.blocks[i : i + layers], banks[(i // layers) % 2])
            for i in range(0, len(self.blocks), layers)
        ]
        for current, following in zip(self.refresh_buckets, self.refresh_buckets[1:], strict=False):
            current.next = following
        if self.layout is not None:
            for bucket in self.refresh_buckets:
                bucket.configure()

    def share_replica_gradients(self, bucket_layers=1, schedule="ready"):
        """Reuse FC1/FC2 replica gradients across layers, merging after each microbatch."""
        if self.primary_only:
            return
        if self.training or self.inflight is not None or self.deferred is not None:
            raise ValueError("Sharing replica gradients requires idle expert layers")
        if schedule not in ("ready", "fc2_early", "prev_layer", "split"):
            raise ValueError(f"Unknown expert replica gradient schedule: {schedule}")
        if schedule != "ready" and bucket_layers == 1:
            raise ValueError("Projection scheduling requires multi-layer gradient buckets")
        if not 1 <= bucket_layers <= len(self.blocks) or (bucket_layers > 1 and not self.overlap):
            raise ValueError("Multi-layer replica gradients require hcc_overlap and a valid layer count")
        for bucket in self.buckets:
            if bucket.fc2_hook is not None:
                bucket.fc2_hook.remove()
        for block in self.blocks:
            block.entry_bucket = None
        if bucket_layers > 1:
            buffers = [
                [p.main_grad.new_zeros((bucket_layers, *p.shape)) for p in self.blocks[0].extra] for _ in range(2)
            ]
            bucket_type = LocalReplicaBucket if self.local_replica else ReplicaGradBucket
            self.buckets = [
                bucket_type(
                    self.blocks[i : i + bucket_layers],
                    buffers[(i // bucket_layers) % 2],
                    schedule,
                    self.blocks[i - 1] if i else None,
                )
                for i in range(0, len(self.blocks), bucket_layers)
            ]
            if self.layout is not None:
                for bucket in self.buckets:
                    bucket.configure()
            self.share_grad = True
            return
        banks = 2 if self.overlap else 1
        if self.buckets:
            for block in self.blocks:
                block.bucket = None
            for block in self.blocks[:banks]:
                for param in block.extra:
                    param.main_grad = torch.zeros_like(param.main_grad)
            self.buckets = ()
        for index, block in enumerate(self.blocks[banks:], start=banks):
            for param, shared in zip(block.extra, self.blocks[index % banks].extra, strict=True):
                if param.shape != shared.shape:
                    raise ValueError("Replica gradient sharing requires identical expert shapes")
                param.main_grad = shared.main_grad
        self.share_grad = True

    def detach(self):
        for b in self.blocks:
            b.layer.experts = b.native
            b.layer.token_dispatcher = b.original
        self.training = False

    def reset(self):
        self.detach()
        self.step = 0
        self.window_steps = 0
        self.history.zero_()
        self.layout = None
        self.full_layout = None
        self.static_layout = None
        for b in self.blocks:
            b.current = self.identity

    def logical_weights(self, tensors):
        """Map the Qwen3 MoE bridge's global physical expert names back to logical IDs."""
        primary = self.layout if self.primary_only else self.layout[:, :, :-1]
        mapping = primary.reshape(len(self.blocks), -1)
        for name, tensor in tensors:
            if ".mlp.experts." in name:
                prefix, suffix = name.split(".mlp.experts.")
                slot, projection = suffix.split(".", 1)
                layer = int(prefix.rsplit(".", 1)[1])
                name = f"{prefix}.mlp.experts.{mapping[layer, int(slot)]}.{projection}"
            yield name, tensor

    def canonicalize(self):
        self.detach()
        for b in self.blocks:
            b.migrate(self.identity)
        # Saving the logical checkpoint must not refit the static policy on a later batch.
        cached = self.static_layout if self.primary_only else None
        self.reset()
        self.static_layout = cached

    @torch.no_grad()
    def schedule(self, data):
        proposed = self.plan(data)
        if proposed is not None:
            self.place(proposed)

    @torch.no_grad()
    def plan(self, data):
        """Decide before touching optimizer state, which may still be on the host."""
        if self.primary_only:
            if self.layout is not None:
                return
            if self.static_layout is not None:
                return self.static_layout
            if not self.balance_once:
                return np.broadcast_to(self.identity, (len(self.blocks), *self.identity.shape)).copy()
        self.step += 1
        self.window_steps += 1
        lens = data["input_ids"].offsets().diff().tolist()
        if self.retain_placement:
            # Exclude the last position before packing, just as in the per-sequence path.
            rows = torch.cat([route[: n - 1] for route, n in zip(data["routed_experts"].unbind(), lens, strict=True)])
            ids = rows.to(device=self.history.device, dtype=torch.long).transpose(0, 1).reshape(len(self.blocks), -1)
            self.history.scatter_add_(1, ids, torch.ones_like(ids))
        else:
            for route, n in zip(data["routed_experts"].unbind(), lens, strict=True):
                ids = (
                    route[: n - 1]
                    .transpose(0, 1)
                    .reshape(len(self.blocks), -1)
                    .to(device=self.history.device, dtype=torch.long)
                )
                self.history.scatter_add_(1, ids, torch.ones_like(ids))
        if self.primary_only:
            # TP peers see identical logical IDs. Scaling all counts by TP preserves the sort.
            dist.all_reduce(self.history, group=self.ep)
            self.static_layout = static_placement(self.history.cpu().numpy(), self.size)
            self.history.zero_()
            self.stats["scheduled"] = True
            return self.static_layout
        if self.step != 1 and self.step % self.interval:
            return
        if self.topology_aware:
            gathered = self.history.new_empty((self.size * len(self.blocks), self.history.shape[1]))
            dist.all_gather_into_tensor(gathered, self.history, group=self.ep)
        else:
            dist.all_reduce(self.history, group=self.ep)
        layout = torch.empty(
            (len(self.blocks), self.size, self.width + 1), device=self.history.device, dtype=torch.long
        )
        if self.ep.rank() == 0:
            if self.topology_aware:
                from .topology_placement import place_by_host

                # TP peers observe the same logical routes. Attribute equal shares
                # within a pair to preserve each host's total source demand.
                raw = gathered.view(self.size, *self.history.shape).cpu().numpy()
                source = raw.transpose(1, 0, 2) / (self.tp * self.window_steps)
                loads = (raw.sum(axis=0) / (self.tp * self.window_steps)).tolist()
                previous = self.full_layout if self.dynamic_copies else self.layout
                candidate = plan_retained(loads, self.size, previous)
                params = self.blocks[0].extra
                elements = sum(p.numel() for p in params)
                row_bytes = 4 * self.blocks[0].layer.config.hidden_size * params[0].element_size() + 4
                horizon = self.interval - 1 if self.step == 1 else self.interval
                chosen = place_by_host(source, candidate, previous, elements, row_bytes, horizon)
                if self.dynamic_copies:
                    from .topology_placement import select_replica_count

                    self.full_layout = chosen
                    chosen = select_replica_count(chosen, source, elements, row_bytes)
            else:
                loads = window_loads(self.history, self.tp, self.window_steps)
                planner = plan_retained if self.retain_placement else solve
                chosen = planner(loads, self.size, self.layout)
            layout.copy_(torch.from_numpy(chosen))
        dist.broadcast(layout, group_src=0, group=self.ep)
        self.history.zero_()
        self.stats["scheduled"] = True
        self.stats["window_steps"] = self.window_steps
        self.window_steps = 0
        proposed = layout.cpu().numpy()
        if np.array_equal(self.layout, proposed):
            return
        if not np.all(np.sort(proposed[:, :, :-1].reshape(len(self.blocks), -1)) == self.identity.ravel()):
            raise ValueError("Invalid HCC master permutation")
        return proposed

    @torch.no_grad()
    def migrate_group(self, blocks, targets):
        """Move identical tensors across several layers in one exchange per state bank."""
        source, send, recv, order, moved = grouped_transfers(blocks, targets, self.group.rank())
        for projection in range(2):
            params = [b.params[projection] for b in blocks]
            masters = [[self.masters[p] for p in row] for row in params]
            banks = [params, masters]
            if self.state.get(masters[0][0]):
                for key in ("exp_avg", "exp_avg_sq"):
                    banks.append([[self.state[p][key] for p in row] for row in masters])
            for bank in banks:
                sample = bank[0][0]
                if source:
                    packed = torch.stack([bank[layer][slot] for layer, slot in source])
                else:
                    packed = sample.new_empty((0, *sample.shape))
                received = sample.new_empty((len(order), *sample.shape))
                dist.all_to_all_single(received, packed, recv, send, group=self.group)
                for row, (layer, slot) in zip(received.unbind(), order, strict=True):
                    bank[layer][slot].copy_(row)
        for b, target in zip(blocks, targets, strict=True):
            b.current = target
        return moved

    def place_retained(self, proposed):
        changed = (
            np.arange(len(self.blocks))
            if self.layout is None
            else np.flatnonzero(np.any(proposed != self.layout, axis=(1, 2)))
        )
        active = [i for i in changed if not np.array_equal(self.blocks[i].current, proposed[i, :, :-1])]
        for start in range(0, len(active), 4):
            indices = active[start : start + 4]
            self.stats["moved"] += self.migrate_group([self.blocks[i] for i in indices], proposed[indices, :, :-1])
        self.layout = proposed
        for i in changed:
            self.blocks[i].configure(proposed[i])
        for bucket in self.buckets:
            bucket.configure()
        for bucket in self.refresh_buckets:
            bucket.configure()

    @torch.no_grad()
    def place(self, proposed):
        if self.primary_only:
            for block, target in zip(self.blocks, proposed, strict=True):
                self.stats["moved"] += block.migrate(target)
                block.slot_sources = torch.as_tensor(target.ravel(), device=self.history.device)
            self.layout = proposed
            return
        if self.retain_placement:
            return self.place_retained(proposed)
        self.layout = proposed
        for b, row in zip(self.blocks, self.layout, strict=True):
            self.stats["moved"] += b.migrate(row[:, :-1])
            b.configure(row)
        for bucket in self.buckets:
            bucket.configure()
        for bucket in self.refresh_buckets:
            bucket.configure()

    def __call__(self, data, forward_only):
        self.stats = dict(scheduled=False, moved=0, merged=0, buckets=0)
        if not forward_only:
            self.schedule(data)
        if self.layout is None:
            return
        self.training = not forward_only
        split = self.permutation == "fused_split"
        if split and self.replica_stream is None:
            cfg = self.blocks[0].layer.config
            if (
                cfg.activation_func != torch.nn.functional.silu
                or not cfg.gated_linear_unit
                or cfg.moe_apply_probs_on_input
            ):
                raise ValueError("Split replicas require SwiGLU with output weighting")
            self.replica_stream = torch.cuda.Stream()
        for b in self.blocks:
            if self.training and b.checkpointed is not None:
                b.layer.experts = b.checkpointed
            else:
                b.layer.experts = b.native if split else b.ext
            b.layer.token_dispatcher = b.dispatcher
            b.remaining = self.micro_count if self.training else 0
            for p in b.extra:
                p.grad = None
                p.main_grad.zero_()
        if self.primary_only:
            return
        if self.overlap:
            self.stream.wait_stream(self.device_module.current_stream())
            with self.device_module.stream(self.stream):
                first = self.refresh_buckets[0] if self.refresh_buckets else self.blocks[0]
                first.refresh()
        else:
            for b in self.blocks:
                b.refresh()
