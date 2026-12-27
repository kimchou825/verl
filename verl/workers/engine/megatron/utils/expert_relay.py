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


"""Online two-host coalescing and relay plans for an 8+8 expert-parallel group."""

import ctypes
import functools
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .replica_routes import _mark_peer_tokens


@functools.cache
def relay_selector():
    """Load the CPU scheduler once. Its input is one remote GPU bit mask per local token."""
    with tempfile.TemporaryDirectory() as build:
        lib = Path(build) / "relay.so"
        source = Path(__file__).with_name("relay_select.c")
        subprocess.run(["cc", "-O3", "-std=c11", "-fPIC", "-shared", str(source), "-o", str(lib)], check=True)
        select = ctypes.CDLL(str(lib)).select_relay
        select.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)
        select.restype = None
    return select


def choose_hubs(masks):
    # Slot 8 marks rows without a remote destination.
    host = masks.cpu()
    picked = torch.full_like(host, 8)
    relay_selector()(host.data_ptr(), host.numel(), picked.data_ptr())
    return picked.to(masks.device)


def peer_offsets(counts, rank):
    """Base of each source's direct and forwarded rows in a destination's receive buffer."""
    other = 8 if rank < 8 else 0
    a = counts[:, :16]
    b = counts[rank // 8 * 8 : rank // 8 * 8 + 8, 16:].view(8, 8, 8)
    direct = a[:rank].sum(0, dtype=torch.int32)
    # Arrival order in the second all-to-all is relay rank, source rank, token.
    by_hub = b.sum(0, dtype=torch.int32)
    preceding = by_hub.cumsum(0, dtype=torch.int32) - by_hub
    start = a[:, other : other + 8].sum(0, dtype=torch.int32)
    forwarded = start + preceding + b[: rank % 8].sum(0, dtype=torch.int32)
    return torch.cat((direct, forwarded.flatten()))


def splits(matrix, rank):
    """CPU split sizes for the two successive all-to-all operations."""
    first = matrix[:, :16]
    other = 8 if rank < 8 else 0
    hops = matrix[other : other + 8, 16:].reshape(8, 8, 8).sum(0)
    return (
        first[rank].astype("int64"),
        first[:, rank].astype("int64"),
        hops[rank % 8].astype("int64"),
        hops[:, rank % 8].astype("int64"),
    )


@triton.jit
def _emit(keys, first, hub, mask, prefix, bases, send_start, packed, inverse, onward, n, rows, remote, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < n
    key = tl.load(keys + i, live, other=0)
    dst = key // rows
    token = key % rows
    h = tl.load(hub + token).to(tl.int32)
    away = dst // 8 == remote // 8
    forwarded = away & (dst % 8 != h)
    edge = tl.where(forwarded, 16 + 8 * h + dst % 8, dst)
    ordinal = tl.load(prefix + edge * rows + token, live, other=0) - 1
    start = tl.load(bases + edge, live, other=0)
    tl.store(inverse + i, start + ordinal, live)
    first_hit = tl.load(first + key) == i
    direct = live & first_hit & ~forwarded
    pos = tl.load(send_start + dst) + ordinal
    tl.store(packed + pos, token, direct)
    # Only one expert row at the relay carries the fan-out for this token.
    bits = tl.load(mask + token).to(tl.int32) & ~(1 << (dst % 8))
    tl.store(onward + i, tl.where(direct & away, bits, 0), live)


def relay_dispatch(x, indices, scores, input_splits, group):
    rows, n = x.size(0), indices.numel()
    rank = group.rank()
    other = 8 if rank < 8 else 0
    first = indices.new_full((16 * rows,), n, dtype=torch.int32)
    keys = indices.new_empty(n, dtype=torch.int32)
    grid = (triton.cdiv(n, 256),)
    _mark_peer_tokens[grid](indices, input_splits.cumsum(0, dtype=torch.int32), first, keys, n, rows, 16, 256)
    direct = (first < n).view(16, rows)
    remote = direct[other : other + 8]
    peers = torch.arange(8, device=x.device, dtype=torch.int32)[:, None]
    masks = (remote * (1 << peers)).sum(0, dtype=torch.int32).to(torch.uint8)
    hub = choose_hubs(masks)
    chosen = hub[None, :] == peers
    hop = chosen[:, None, :] & (remote & ~chosen)[None, :, :]
    remote.copy_(chosen)
    # Sixteen first-hop peers followed by (relay,destination) in the opposite host.
    prefix = torch.cat((direct, hop.flatten(0, 1))).cumsum(1, dtype=torch.int32)
    send_counts = prefix[:, -1].contiguous() if rows else first.new_zeros(80)
    counts = send_counts.new_empty((16, 80))
    dist.all_gather_into_tensor(counts, send_counts.unsqueeze(0), group=group)
    host = counts.to("cpu", non_blocking=True)
    ready = torch.cuda.current_stream().record_event()
    bases = peer_offsets(counts, rank)
    send_start = send_counts[:16].cumsum(0, dtype=torch.int32) - send_counts[:16]
    packed = indices.new_empty(n)
    inverse = keys.new_empty(n)
    onward = scores.new_empty(n)
    _emit[grid](keys, first, hub, masks, prefix, bases, send_start, packed, inverse, onward, n, rows, other, 256)
    bits = inverse.view(scores.dtype).view(n, 4 // scores.element_size())
    # Keep the full int32 inverse as raw bits. The integer mask is exact in BF16.
    meta = torch.cat((scores[:, None], bits, onward[:, None]), dim=1)
    ready.synchronize()
    send, recv, tx, rx = splits(host.numpy(), rank)
    ids = packed[: int(send.sum())]
    return x.index_select(0, ids), meta, send, recv, ids, tx, rx


@triton.jit
def _receive_masks(index, meta, masks, n, stride, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < n
    bits = tl.load(meta + i * stride, live, other=0).to(tl.int32)
    row = tl.load(index + i, live, other=0)
    tl.store(masks + row, bits, live & (bits != 0))


def forwarding_rows(meta, rows, total):
    """Expand forwarding indices in destination-major and first-hop receive order."""
    index = meta[:, 1:-1].detach().clone(memory_format=torch.contiguous_format).view(torch.int32)
    masks = index.new_zeros(rows)
    _receive_masks[(triton.cdiv(len(meta), 256),)](index, meta[:, -1], masks, len(meta), meta.stride(0), 256)
    peers = torch.arange(8, device=meta.device, dtype=torch.int32)[:, None]
    dest = (masks & (1 << peers)) != 0
    ids = torch.nonzero_static(dest, size=total)[:, 1].contiguous()
    return ids
