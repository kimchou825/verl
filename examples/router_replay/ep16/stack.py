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

"""BF16 expert replay with real Megatron all-to-all operations and grouped GEMMs."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core.tensor_parallel.mappings import all_to_all
from torch.utils.checkpoint import checkpoint

from verl.workers.engine.megatron.utils.expert_relay import forwarding_rows, relay_dispatch
from verl.workers.engine.megatron.utils.resident_experts import CombinePeerRows


def encode(ids):
    return ((ids[:, None] >> torch.arange(17, device=ids.device)) & 1).to(torch.bfloat16)


def layer(x, scores, weights, q, host, check=False):
    group = dist.group.WORLD
    p = scores.index_select(0, q.score)
    send, meta, tx, rx, restore, tx2, rx2 = relay_dispatch(x, q.ids, p, q.sizes, group)
    first = all_to_all(group, send, rx, tx)
    packet = all_to_all(group, meta, q.rx, q.tx)
    via = forwarding_rows(packet, len(first), int(tx2.sum()))
    second = all_to_all(host, first.index_select(0, via), rx2, tx2)
    shared = torch.cat((first, second))
    inverse = packet[:, 1:3].detach().clone(memory_format=torch.contiguous_format).view(torch.int32)
    order = inverse.flatten().index_select(0, q.order).long()
    prob = packet[:, 0].index_select(0, q.order)

    def experts(inp, gates):
        values = inp.index_select(0, order)
        if check:
            assert torch.equal(values, encode(q.ref))
            assert torch.equal(gates, (q.ref_branch + 1).to(gates.dtype))
            return values * gates[:, None]
        a, b = weights
        gate, up = torch._grouped_mm(values, a.transpose(1, 2), offs=q.offsets).chunk(2, dim=-1)
        return torch._grouped_mm(F.silu(gate) * up * gates[:, None], b.transpose(1, 2), offs=q.offsets)

    if check:
        out = experts(shared, prob)
    else:
        out = checkpoint(experts, shared, prob, use_reentrant=True, preserve_rng_state=False)
    merged = CombinePeerRows.apply(out, order, len(shared))
    direct, hop = merged.split((len(first), len(second)))
    back = all_to_all(host, hop, tx2, rx2)
    merged = direct + CombinePeerRows.apply(back, via, len(first))
    result = all_to_all(group, merged, tx, rx)
    return CombinePeerRows.apply(result, restore, len(x))


def execute(inp, prob, weights, plans, host, seed, pipeline):
    x = inp
    for i, (params, q) in enumerate(zip(weights, plans, strict=True)):
        if pipeline is not None:
            pipeline.pre(i)
        x = x + layer(x, prob[i], params, q, host) * 0.125
    x.backward(seed)
    return x.detach()
