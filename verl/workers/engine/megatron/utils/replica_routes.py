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
