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

"""Prepare physical expert columns in the layout used by Megatron's token permutation."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _physical_columns(
    mask,
    probs,
    sources,
    out_mask,
    out_probs,
    rows,
    slots: tl.constexpr,
    m0,
    m1,
    p0,
    p1,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    e = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
    mapped = tl.load(sources + e, mask=e < slots, other=-1)
    valid = (t[:, None] < rows) & (mapped[None, :] >= 0)
    logical = tl.maximum(mapped, 0)
    bits = tl.load(mask + t[:, None] * m0 + logical[None, :] * m1, mask=valid, other=0)
    values = tl.load(probs + t[:, None] * p0 + logical[None, :] * p1, mask=valid, other=0.0)
    offset = e[:, None] * rows + t[None, :]
    write = (e[:, None] < slots) & (t[None, :] < rows)
    tl.store(out_mask + offset, tl.trans(bits), mask=write)
    tl.store(out_probs + offset, tl.trans(values), mask=write)


class FusedRoutes(torch.autograd.Function):
    """Remap both matrices once; Megatron's expert-major views are already contiguous."""

    @staticmethod
    def forward(ctx, mask, probs, dest, sources):
        ctx.save_for_backward(dest)
        rows, slots = mask.size(0), sources.numel()
        physical = mask.new_empty((slots, rows))
        scores = probs.new_empty((slots, rows))
        if rows:
            _physical_columns[(triton.cdiv(rows, 32), triton.cdiv(slots, 32))](
                mask,
                probs,
                sources,
                physical,
                scores,
                rows,
                slots,
                *mask.stride(),
                *probs.stride(),
                32,
                32,
            )
        return physical.T, scores.T

    @staticmethod
    def backward(ctx, grad_mask, grad_scores):
        (dest,) = ctx.saved_tensors
        return None, grad_scores.index_select(1, dest), None, None


@triton.jit
def _route_tiles(
    mask,
    probs,
    sources,
    counts,
    offsets,
    indices,
    scores,
    logical_indices,
    rows,
    slots: tl.constexpr,
    experts: tl.constexpr,
    sm0,
    sm1,
    sp0,
    sp1,
    WRITE: tl.constexpr,
    B: tl.constexpr,
    E: tl.constexpr,
):
    tile = tl.program_id(0)
    t = tile * B + tl.arange(0, B)
    slot = tl.program_id(1) * E + tl.arange(0, E)
    column = tl.load(sources + slot, slot < slots, other=-1)
    valid = (column[None, :] >= 0) & (t[:, None] < rows)
    logical = tl.maximum(column, 0)
    hit = tl.load(mask + t[:, None] * sm0 + logical[None, :] * sm1, valid, other=0).to(tl.int32)
    block = slot * tl.num_programs(0) + tile
    if WRITE:
        end = tl.load(offsets + block, slot < slots, other=0)
        # Increasing row order in each physical expert matches stable native permute.
        pos = end[None, :] - tl.sum(hit, 0)[None, :] + tl.cumsum(hit, 0) - 1
        selected = hit != 0
        val = tl.load(probs + t[:, None] * sp0 + logical[None, :] * sp1, selected, other=0)
        tl.store(indices + pos, t[:, None], selected)
        tl.store(scores + pos, val, selected)
        tl.store(logical_indices + pos, t[:, None] * experts + logical[None, :], selected)
    else:
        tl.store(counts + block, tl.sum(hit, 0), slot < slots)


def count_routes(mask, sources):
    """Count selected rows per physical expert and token tile for Megatron's split metadata."""
    rows, experts = mask.shape
    slots = sources.numel()
    tiles = triton.cdiv(rows, 128)
    counts = mask.new_empty((slots, tiles), dtype=torch.int32)
    _route_tiles[(tiles, triton.cdiv(slots, 16))](
        mask, None, sources, counts, None, None, None, None, rows, slots, experts, *mask.stride(), 0, 0, False, 128, 16
    )
    return counts


@triton.jit
def _restore_scores(grad, logical, out, n, stride, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    dest = tl.load(logical + i, i < n, other=0)
    values = tl.load(grad + i * stride, i < n, other=0)
    tl.store(out + dest, values, i < n)


class DispatchRoutes(torch.autograd.Function):
    """Emit native permutation indices and selected scores without dense physical matrices."""

    @staticmethod
    def forward(ctx, mask, probs, sources, counts, size):
        rows, experts = mask.shape
        slots, tiles = counts.shape
        offsets = counts.flatten().cumsum(0, dtype=torch.int32)
        indices = probs.new_empty(size, dtype=torch.long)
        logical = probs.new_empty(size, dtype=torch.int32)
        scores = probs.new_empty(size)
        _route_tiles[(tiles, triton.cdiv(slots, 16))](
            mask,
            probs,
            sources,
            counts,
            offsets,
            indices,
            scores,
            logical,
            rows,
            slots,
            experts,
            *mask.stride(),
            *probs.stride(),
            True,
            128,
            16,
        )
        ctx.save_for_backward(logical)
        ctx.shape = probs.shape
        return indices, scores

    @staticmethod
    def backward(ctx, grad_ids, grad_scores):
        (logical,) = ctx.saved_tensors
        grad = grad_scores.new_zeros(ctx.shape)
        n = logical.numel()
        if n:
            _restore_scores[(triton.cdiv(n, 256),)](grad_scores, logical, grad, n, grad_scores.stride(0), 256)
        return None, grad, None, None, None


@triton.jit
def _local_quotas(old, owner, ids, new, S: tl.constexpr, E: tl.constexpr, N: tl.constexpr):
    """Match the kth remote row in one direction with the kth in the opposite direction."""
    src = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(ids + slot)
    ranks = tl.arange(0, N)
    targets = tl.load(owner + ranks * E + expert)
    rows = tl.load(old + ranks * S + targets)
    remote = (targets // (S // 2)) != (ranks // (N // 2))
    outbound = tl.where(remote, rows, 0)
    same = ranks // (N // 2) == src // (N // 2)
    prior = tl.sum(tl.where(same & (ranks < src), outbound, 0), 0)
    demand = tl.sum(tl.where(ranks == src, outbound, 0), 0)
    inbound = tl.where(same, 0, outbound)
    ends = tl.cumsum(inbound, 0)
    overlap = tl.maximum(0, tl.minimum(ends, prior + demand) - tl.maximum(ends - inbound, prior))
    matched = tl.sum(overlap, 0)
    local = tl.sum(tl.where(targets == slot, overlap, 0), 0)
    original = tl.load(owner + src * E + expert)
    result = tl.load(old + src * S + slot) + local - tl.where(slot == original, matched, 0)
    tl.store(new + src * S + slot, result)


@triton.jit
def _refill_budget(
    old, owner, ids, budget, S: tl.constexpr, E: tl.constexpr, N: tl.constexpr, W: tl.constexpr
):
    # Each destination owns S // N slots, including its replica. The padded
    # slot width W can exceed the rank count N (17 slots for E256, EP16).
    dst = tl.program_id(0)
    r = tl.arange(0, N)
    z = tl.arange(0, N * W)
    physical = z // W * (S // N) + z % W
    valid = z % W < S // N
    recv = tl.load(old + r[:, None] * S + physical[None, :], valid[None, :], other=0)
    rows = tl.sum(tl.reshape(tl.sum(recv, 0), (N, W)), 1)
    free = tl.max(rows, 0) - tl.sum(tl.where(r == dst, rows, 0), 0)

    local = tl.arange(0, W)
    slot = dst * (S // N) + local
    live = local < S // N
    logical = tl.load(ids + slot, live, other=0)
    target = tl.load(owner + r[:, None] * E + logical[None, :])
    weight = tl.load(old + r[:, None] * S + target)
    same_src = r[:, None] // (N // 2) == dst // (N // 2)
    same_dst = target // (S // 2) == dst // (N // 2)
    delta = tl.sum(tl.where(same_src, weight, 0) - tl.where(same_dst, weight, 0), 0)
    # Ignore disabled slots even if their placeholder ID has positive unsatisfied demand.
    active = tl.load(owner + dst * E + logical) == slot
    need = tl.where(live & active, tl.maximum(0, delta), 0)
    denom = tl.maximum(1, tl.maximum(tl.sum(need, 0), free))
    take = (need.to(tl.int64) * free // denom).to(tl.int32)
    tl.store(budget + slot, take, live)


@triton.jit
def _paired_refill(
    old, owner, ids, budget, new, S: tl.constexpr, E: tl.constexpr, N: tl.constexpr
):
    src = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(ids + slot)
    ranks = tl.arange(0, N)
    targets = tl.load(owner + ranks * E + expert)
    rows = tl.load(old + ranks * S + targets)
    remote = (targets // (S // 2)) != (ranks // (N // 2))
    outbound = tl.where(remote, rows, 0)
    same = ranks // (N // 2) == src // (N // 2)
    prior = tl.sum(tl.where(same & (ranks < src), outbound, 0), 0)
    demand = tl.sum(tl.where(ranks == src, outbound, 0), 0)
    inbound = tl.where(same, 0, outbound)
    ends = tl.cumsum(inbound, 0)
    overlap = tl.maximum(
        0, tl.minimum(ends, prior + demand) - tl.maximum(ends - inbound, prior)
    )
    matched = tl.sum(overlap, 0)
    local = tl.sum(tl.where(targets == slot, overlap, 0), 0)

    # Only unmet requests after opposite-flow pairing can consume headroom.
    settled = tl.sum(inbound, 0)
    lo = tl.maximum(0, prior - settled)
    hi = tl.maximum(0, prior + demand - settled)
    allowance = tl.load(
        budget + targets, same & (targets // (S // N) == ranks), other=0
    )
    total = tl.sum(allowance, 0)
    offset = tl.sum(tl.where(targets < slot, allowance, 0), 0)
    size = tl.sum(tl.where(targets == slot, allowance, 0), 0)
    take = tl.maximum(0, tl.minimum(hi, offset + size) - tl.maximum(lo, offset))
    give = tl.minimum(hi, total) - tl.minimum(lo, total)
    original = tl.load(owner + src * E + expert)
    result = (
        tl.load(old + src * S + slot)
        + local
        + take
        - tl.where(slot == original, matched + give, 0)
    )
    tl.store(new + src * S + slot, result)


def local_quotas(old, owner, ids, refill=False):
    if refill:
        n, slots = old.shape
        budget = old.new_empty((slots,))
        result = old.new_empty(old.shape)
        width = triton.next_power_of_2(slots // n)
        _refill_budget[(n,)](old, owner, ids, budget, slots, owner.shape[1], n, width, num_warps=4)
        _paired_refill[(n, slots)](old, owner, ids, budget, result, slots, owner.shape[1], n, num_warps=1)
        return result
    n, slots = old.shape
    result = torch.empty_like(old)
    _local_quotas[(n, slots)](old, owner, ids, result, slots, owner.shape[1], n, num_warps=1)
    return result


@triton.jit
def _quota_offsets(sizes, ids, bounds, S: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.program_id(0)
    expert = tl.load(ids + slot)
    k = tl.arange(0, BLOCK)
    group = tl.load(ids + k, k < slot, other=-1)
    length = tl.load(sizes + k, k < slot, other=0)
    # First logical row assigned to this copy, and its physical output offset.
    start = tl.sum(tl.where(group == expert, length, 0), 0)
    tl.store(bounds + slot, start)
    tl.store(bounds + S + slot, tl.sum(length, 0) - start)


@triton.jit
def _local_routes(
    mask,
    probs,
    ids,
    owner,
    ends,
    sizes,
    bounds,
    indices,
    scores,
    logical_indices,
    rows,
    slots: tl.constexpr,
    experts: tl.constexpr,
    sm0,
    sm1,
    sp0,
    sp1,
    B: tl.constexpr,
    E: tl.constexpr,
):
    tile = tl.program_id(0)
    t = tile * B + tl.arange(0, B)
    slot = tl.program_id(1) * E + tl.arange(0, E)
    valid_slot = slot < slots
    length = tl.load(sizes + slot, valid_slot, other=0)
    column = tl.load(ids + slot, valid_slot, other=0)
    original = tl.load(owner + column)
    base = original * tl.num_programs(0)
    begin = tl.load(ends + base + tile - 1, tile > 0, other=0)
    start = tl.load(bounds + slot, valid_slot, other=0)
    shift = tl.load(bounds + slots + slot, valid_slot, other=0)
    valid = (length[None, :] > 0) & (t[:, None] < rows)
    hit = tl.load(mask + t[:, None] * sm0 + column[None, :] * sm1, valid, other=0).to(tl.int32)
    row = begin[None, :] + tl.cumsum(hit, 0) - 1
    take = (hit != 0) & (row >= start[None, :]) & (row < start[None, :] + length[None, :])
    pos = row + shift[None, :]
    val = tl.load(probs + t[:, None] * sp0 + column[None, :] * sp1, take, other=0)
    tl.store(indices + pos, t[:, None], take)
    tl.store(scores + pos, val, take)
    tl.store(logical_indices + pos, t[:, None] * experts + column[None, :], take)


class LocalRoutes(DispatchRoutes):
    """Keep physical quotas while emitting each logical assignment exactly once."""

    @staticmethod
    def forward(ctx, mask, probs, placement, counts, size):
        ids, owner, sizes = placement
        slots, tiles = counts.shape
        rows, experts = mask.shape
        bounds = sizes.new_empty(2 * slots)
        _quota_offsets[(slots,)](sizes, ids, bounds, slots, triton.next_power_of_2(slots))
        ends = counts.cumsum(1, dtype=torch.int32)
        indices = probs.new_empty(size, dtype=torch.long)
        logical = probs.new_empty(size, dtype=torch.int32)
        scores = probs.new_empty(size)
        _local_routes[(tiles, triton.cdiv(slots, 16))](
            mask,
            probs,
            ids,
            owner,
            ends,
            sizes,
            bounds,
            indices,
            scores,
            logical,
            rows,
            slots,
            experts,
            *mask.stride(),
            *probs.stride(),
            128,
            16,
        )
        ctx.save_for_backward(logical)
        ctx.shape = probs.shape
        return indices, scores


@triton.jit
def _mark_peer_tokens(indices, peer_ends, first, keys, n, rows, EP: tl.constexpr, B: tl.constexpr):
    # A physical expert sort also sorts by peer. Inclusive comparison skips
    # empty peers whose cumulative end is the same as the preceding peer's.
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < n
    ends = tl.load(peer_ends + tl.arange(0, EP))
    dst = tl.sum((i[:, None] >= ends[None, :]).to(tl.int32), axis=1)
    token = tl.load(indices + i, valid, other=0).to(tl.int32)
    key = dst * rows + token
    tl.store(keys + i, key, valid)
    tl.atomic_min(first + key, i, mask=valid, sem="relaxed")


@triton.jit
def _emit_peer_tokens(first, keys, prefix, recv_start, packed, inverse, n, rows, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < n
    key = tl.load(keys + i, valid, other=0)
    peer = key // rows
    row = tl.load(prefix + key) - 1
    first_hit = tl.load(first + key)
    # A single writer emits each unique (destination, source token) row.
    tl.store(packed + row, key % rows, valid & (i == first_hit))
    peer_base = tl.load(prefix + peer * rows - 1, peer > 0, other=0)
    start = tl.load(recv_start + peer)
    tl.store(inverse + i, row - peer_base + start, valid)


def coalesce_dispatch(x, indices, scores, input_splits, group):
    """Compress X and attach each original route's receive offset to its probability."""
    ep = group.size()
    rows, n = x.shape[0], indices.numel()
    ends = input_splits.cumsum(0, dtype=torch.int32)
    first = indices.new_full((ep * rows,), n, dtype=torch.int32)
    keys = indices.new_empty(n, dtype=torch.int32)
    grid = (triton.cdiv(n, 256),)
    _mark_peer_tokens[grid](indices, ends, first, keys, n, rows, ep, 256)
    prefix = (first < n).cumsum(0, dtype=torch.int32)
    cumulative = prefix.view(ep, rows)[:, -1]
    unique = torch.diff(cumulative, prepend=cumulative.new_zeros(1))
    counts = unique.new_empty((ep, ep))
    dist.all_gather_into_tensor(counts, unique.unsqueeze(0), group=group)

    # A2A concatenates received rows in source rank order. Transfer only the
    # small count matrix to the CPU, while preparing the data on the GPU.
    host = counts.to("cpu", non_blocking=True)
    copied = torch.cuda.current_stream().record_event()
    recv_start = counts[: group.rank()].sum(0, dtype=torch.int32)
    packed = indices.new_empty(n)
    inverse = indices.new_empty(n, dtype=torch.int32)
    _emit_peer_tokens[grid](first, keys, prefix, recv_start, packed, inverse, n, rows, 256)
    # Carry the int32 as raw bits alongside the score. Only scores receive
    # gradients. BF16 uses two extra lanes, FP32 uses one.
    bits = inverse.view(scores.dtype).view(n, 4 // scores.element_size())
    metadata = torch.cat((scores[:, None], bits), dim=1)
    copied.synchronize()
    matrix = host.numpy()
    send = matrix[group.rank()].astype("int64")
    recv = matrix[:, group.rank()].astype("int64")
    unique_ids = packed[: int(send.sum())]
    return x.index_select(0, unique_ids), metadata, send, recv, unique_ids
