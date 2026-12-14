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
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor
from torch.optim._functional import adamw

# Bound temporary FP64 workspace even for the embedding and output projections.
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


@torch.no_grad()
def prepare_shard(param, state, group):
    """Pack each local FP32 shard in bounded chunks, before backward."""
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
def patch_shard(policy, packed, grad, step, group):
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
        target[start : start + CHUNK][idx] = block.weight.bfloat16()
