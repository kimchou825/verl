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

"""Token-chunked, unsmoothed vocabulary-parallel cross entropy for BF16 logits."""

import torch
import torch.distributed as dist
from megatron.core.parallel_state import get_tensor_model_parallel_group

CHUNK_ELEMENTS = 32 * 1024 * 1024


def _chunks(logits):
    """Use full vocabulary rows and balance the tail to preserve the CUDA reduction layout."""
    nrows, width = logits.shape
    chunk_rows = max(1, CHUNK_ELEMENTS // width)
    parts = (nrows + chunk_rows - 1) // chunk_rows
    work = logits.new_empty((min(chunk_rows, nrows), width), dtype=torch.float32)
    for i in range(parts):
        lo, hi = i * nrows // parts, (i + 1) * nrows // parts
        rows = slice(lo, hi)
        yield rows, work[: hi - lo].copy_(logits[rows])


class _VocabCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, group, temperature):
        width = logits.size(-1)
        start = group.rank() * width
        mask = (labels < start) | (labels >= start + width)
        target = (labels.long() - start).masked_fill_(mask, 0)

        # Widen only the selected maxima. Input values are exactly representable in FP32.
        maximum = logits.max(dim=-1).values.float().div_(temperature)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        selected = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1).float().div_(temperature) - maximum
        selected.masked_fill_(mask, 0)
        denominator = torch.empty_like(maximum)
        flat_max = maximum.reshape(-1, 1)
        flat_sum = denominator.view(-1)
        for rows, work in _chunks(logits.reshape(-1, width)):
            work.div_(temperature.reshape(-1, 1)[rows]).sub_(flat_max[rows]).exp_()
            torch.sum(work, dim=-1, out=flat_sum[rows])
        dist.all_reduce(selected, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(denominator, op=dist.ReduceOp.SUM, group=group)
        ctx.save_for_backward(logits, maximum, denominator, mask, target, temperature)
        return denominator.log() - selected

    @staticmethod
    def backward(ctx, grad_output):
        logits, maximum, denominator, mask, target, temperature = ctx.saved_tensors
        width = logits.size(-1)
        flat = logits.reshape(-1, width)
        grad = torch.empty_like(flat, memory_format=torch.contiguous_format)
        flat_max, flat_sum = maximum.view(-1, 1), denominator.view(-1, 1)
        target = target.reshape(-1)
        update = 1.0 - mask.reshape(-1).float()
        upstream = grad_output.reshape(-1, 1)
        arange = torch.arange(min(max(1, CHUNK_ELEMENTS // width), len(flat)), device=logits.device)
        for rows, work in _chunks(flat):
            work.div_(temperature.reshape(-1, 1)[rows]).sub_(flat_max[rows]).exp_().div_(flat_sum[rows])
            work[arange[: len(work)], target[rows]] -= update[rows]
            work.mul_(upstream[rows]).div_(temperature.reshape(-1, 1)[rows])
            grad[rows].copy_(work)
        return grad.view_as(logits), None, None, None


def low_memory_log_probs(logits, labels, temperature):
    """Preserve FP32 scaling and reductions with a BF16 input and gradient."""
    return -_VocabCrossEntropy.apply(logits, labels, get_tensor_model_parallel_group(), temperature)
