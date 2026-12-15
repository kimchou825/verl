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

"""Select and update the CPU AdamW coordinates needed to publish a BF16 policy."""

import math
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor
from torch.optim._functional import adamw

# Indices are local to the same chunk during preparation and publication.
CHUNK = 2**22


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@dataclass
class Candidates:
    indices: torch.Tensor
    weight: torch.Tensor
    avg: torch.Tensor
    avg_sq: torch.Tensor


def candidate_mask(weight, avg, avg_sq, step, group):
    """Bound the next AdamW update for every possible clipped gradient."""
    b1, b2 = group["betas"]
    lr = group["lr"]
    d = math.sqrt(1 - b2**step)
    # Cauchy-Schwarz, with (sqrt(v') + eps*d)^2 >= v' + (eps*d)^2.
    history = (b1 * avg.double()).square() / (b2 * avg_sq.double() + (group["eps"] * d) ** 2)
    radius = (lr * d / (1 - b1**step)) * (history + (1 - b1) ** 2 / (1 - b2)).sqrt()
    center = weight * (1 - lr * group["weight_decay"])
    radius *= 1 + 32 * torch.finfo(torch.float32).eps
    inf = torch.full_like(center, torch.inf)
    lo = torch.nextafter((center - radius).float(), -inf)
    hi = torch.nextafter((center + radius).float(), inf)
    original = weight.bfloat16().view(torch.int16)
    return (lo.bfloat16().view(torch.int16) != original) | (hi.bfloat16().view(torch.int16) != original)


@cache
def candidate_kernel():
    from torch.utils.cpp_extension import load

    flags = ["-O3", "-ffp-contract=off", "-fno-math-errno"]
    if sys.platform == "linux" and torch.backends.openmp.is_available():
        flags.extend(["-fopenmp", "-march=native"])
    return load(
        name="verl_bf16_candidates",
        sources=[str(Path(__file__).with_suffix(".cpp"))],
        extra_cflags=flags,
    )


@torch.no_grad()
def prepare_shard(param, state, group):
    """Scan each FP32 shard once, packing only possible BF16 changes."""
    weight = local(param).reshape(-1).contiguous()
    m = local(state["exp_avg"]).reshape(-1).contiguous() if state else None
    v = local(state["exp_avg_sq"]).reshape(-1).contiguous() if state else None
    step = int(state["step"].item()) + 1 if state else 1
    b1, b2 = group["betas"]
    d = math.sqrt(1 - b2**step)
    args = (
        b1,
        b2,
        (group["eps"] * d) ** 2,
        (1 - b1) ** 2 / (1 - b2),
        group["lr"] * d / (1 - b1**step),
        1 - group["lr"] * group["weight_decay"],
    )
    kernel = candidate_kernel()
    packed = []
    for start in range(0, weight.numel(), CHUNK):
        part = slice(start, start + CHUNK)
        tensors = kernel.pack(weight[part], m[part] if state else None, v[part] if state else None, *args)
        packed.append(Candidates(*tensors))
    return packed


@torch.no_grad()
def reference_shard(param, state, group):
    """Evaluate the tensor expression on the same inputs for verification."""
    weight = local(param)
    if weight.device.type != "cpu" or weight.dtype != torch.float32:
        raise ValueError("Expected FP32 CPU parameters under FSDP2 CPUOffloadPolicy")
    m = local(state["exp_avg"]).reshape(-1) if state else None
    v = local(state["exp_avg_sq"]).reshape(-1) if state else None
    step = int(state["step"].item()) + 1 if state else 1
    packed = []
    for start in range(0, weight.numel(), CHUNK):
        part = weight.reshape(-1)[start : start + CHUNK]
        avg = m[start : start + CHUNK] if state else torch.zeros_like(part)
        avg_sq = v[start : start + CHUNK] if state else avg
        index = candidate_mask(part, avg, avg_sq, step, group).nonzero().flatten().int()
        packed.append(Candidates(index, part[index], avg[index], avg_sq[index]))
    return packed


@torch.no_grad()
def patch_shard(policy, packed, grad, step, group, changes=None):
    """Consume a packed copy once. The supplied gradient has already been clipped."""
    gradient = local(grad).reshape(-1)
    target = policy.view(-1)
    b1, b2 = group["betas"]
    for i, block in enumerate(packed):
        idx = block.indices
        if idx.numel() == 0:
            continue
        start = i * CHUNK
        selected = gradient[start : start + CHUNK][idx]
        adamw(
            [block.weight],
            [selected],
            [block.avg],
            [block.avg_sq],
            [],
            [torch.tensor(float(step), device="cpu")],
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
        next_values = block.weight.bfloat16()
        if changes is None:
            target[start : start + CHUNK][idx] = next_values
        else:
            patch = candidate_kernel().publish(target, idx, next_values, start)
            if len(patch):
                changes.append(patch)
