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

"""One temporary SwiGLU replica per EP rank. Only the original owns optimizer state."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclass
class Placement:
    # Indexed by destination EP rank. Every owner supplies exactly one slot.
    experts: list[int]
    numerator: list[int]
    denominator: list[int]


def balance(load: list[int], size: int) -> Placement:
    """Pair heavy ranks with light ones. Move at most half of the hottest expert."""
    width = len(load) // size
    totals = [sum(load[i : i + width]) for i in range(0, len(load), width)]
    order = sorted(range(size), key=totals.__getitem__)
    experts, move, count = [0] * size, [0] * size, [1] * size
    for src, dst in zip(order, reversed(order), strict=True):
        expert = max(range(src * width, (src + 1) * width), key=load.__getitem__)
        experts[dst] = expert
        count[dst] = max(1, load[expert])
        move[dst] = max(0, min(load[expert], totals[src] - totals[dst]) // 2)
    return Placement(experts, move, count)


def static_placements(path, layers, size, width):
    """Read the one-extra-slot layouts from MindSpeed-RL."""
    rows = json.loads(Path(path).read_text())["layer_list"]
    plans = []
    for i, row in enumerate(rows):
        devices = sorted(row["device_list"], key=lambda d: d["device_id"])
        if row["layer_id"] != i or len(devices) != size:
            raise ValueError("Placement must follow model layer order and EP group size")
        experts = []
        for rank, device in enumerate(devices):
            slots = device["device_expert"]
            originals = list(range(rank * width, (rank + 1) * width))
            if device["device_id"] != rank or slots[:-1] != originals:
                raise ValueError("Expected contiguous original experts and one extra slot per rank")
            experts.append(slots[-1])
        if sorted(e // width for e in experts) != list(range(size)):
            raise ValueError("Each EP rank must supply one replica")
        plans.append(Placement(experts, [1] * size, [2] * size))
    if len(plans) != layers:
        raise ValueError("Placement layer count does not match the model")
    return plans


def route_load(routes, num_experts, group):
    """Count logical assignments over the packed, valid R3 replay rows."""
    layers = routes.shape[1]
    counts = torch.zeros((layers, num_experts), device=routes.device, dtype=torch.int64)
    for chunk in routes.split(4096):
        ids = chunk.transpose(0, 1).reshape(layers, -1).long()
        counts.scatter_add_(1, ids, torch.ones_like(ids))
    dist.all_reduce(counts, group=group)
    return counts.tolist()


class Replica:
    def __init__(self, plan, width, group, device):
        self.group = group
        self.rank = group.rank()
        self.width = width
        self.size = group.size()
        self.ids = torch.tensor(plan.experts, device=device)
        self.num = torch.tensor(plan.numerator, device=device)
        self.den = torch.tensor(plan.denominator, device=device)
        owners = [e // width for e in plan.experts]
        dst = owners.index(self.rank)
        self.local = plan.experts[dst] % width
        self.send = [int(i == dst and plan.numerator[dst] > 0) for i in range(self.size)]
        self.recv = [int(i == owners[self.rank] and plan.numerator[self.rank] > 0) for i in range(self.size)]

    def route(self, mask, probs):
        # Deterministic under activation recomputation, including zero-weight selections.
        hits = mask.index_select(1, self.ids)
        ordinal = hits.cumsum(0)
        offset = self.rank * self.num
        move = hits & (((ordinal * self.num + offset) % self.den) < self.num)

        def expand(values):
            selected = values.index_select(1, self.ids)
            original = values.index_copy(1, self.ids, selected.masked_fill(move, 0))
            extra = selected.masked_fill(~move, 0).unsqueeze(-1)
            return torch.cat((original.view(-1, self.size, self.width), extra), dim=-1).flatten(1)

        return expand(mask), expand(probs)

    @torch.no_grad()
    def prepare(self, first, second):
        self.primary = (first, second)
        self.weights = []
        self.grads = []
        for param in self.primary:
            received = param.new_empty((sum(self.recv), *param.shape))
            dist.all_to_all_single(
                received, param.detach().unsqueeze(0)[: sum(self.send)], self.recv, self.send, group=self.group
            )
            if received.size(0):
                weight = received[0].requires_grad_()
                # Accumulate micro-batches in the owner's main gradient dtype.
                buffer = torch.zeros_like(weight, dtype=param.main_grad.dtype)

                def accumulate(leaf, target=buffer):
                    target.add_(leaf.grad)
                    leaf.grad = None

                weight.register_post_accumulate_grad_hook(accumulate)
                self.weights.append(weight)
                self.grads.append(buffer)

    def compute(self, inputs, probs):
        if not self.weights:
            return inputs
        first, second = self.weights
        gate, up = F.linear(inputs, first).chunk(2, dim=-1)
        hidden = (F.silu(gate) * up * probs.unsqueeze(-1)).to(inputs.dtype)
        return F.linear(hidden, second)

    @torch.no_grad()
    def merge(self):
        # Sum before Megatron scales/reduces main_grad, clips the norm and runs AdamW.
        for i, param in enumerate(self.primary):
            grad = param.main_grad.new_empty((sum(self.send), *param.shape))
            outgoing = self.grads[i].unsqueeze(0) if self.grads else grad[:0]
            dist.all_to_all_single(grad, outgoing, self.send, self.recv, group=self.group)
            if grad.size(0):
                param.main_grad.add_(grad[0])
        self.weights.clear()
        self.grads.clear()


def install(model, placement):
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from megatron.core.utils import get_model_config

    class ReplicaDispatcher(MoEAlltoAllTokenDispatcher):
        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            mask, scores = self.replica.route(routing_map, probs)
            return super().dispatch_preprocess(hidden_states, mask, scores)

        def dispatch_postprocess(self, global_input_tokens, global_probs):
            x, counts, probs = super().dispatch_postprocess(global_input_tokens, global_probs)
            split = x.size(0) - int(counts[-1])
            self.extra = self.replica.compute(x[split:], probs[split:])
            return x[:split], counts[:-1], probs[:split]

        def combine_preprocess(self, hidden_states):
            joined = torch.cat((hidden_states, self.extra), dim=0)
            self.extra = None
            return super().combine_preprocess(joined)

    cfg = get_model_config(model)
    pg = get_default_pg_collection()
    size, rank = pg.ep.size(), pg.ep.rank()
    layers = [m for m in model.modules() if isinstance(m, MoELayer)]
    if not layers or len(layers) != cfg.num_layers or size < 2 or pg.expt_tp.size() != 1 or not cfg.moe_grouped_gemm:
        raise ValueError("Replicas require grouped all-MoE layers, PP=1, EP>1 and expert TP=1")
    if (
        model.ddp_config.overlap_grad_reduce
        or model.ddp_config.overlap_param_gather
        or cfg.moe_token_dispatcher_type != "alltoall"
        or cfg.moe_shared_expert_overlap
        or cfg.moe_expert_capacity_factor is not None
        or getattr(cfg, "cuda_graph_impl", None) != "none"
    ):
        raise ValueError("Use non-overlapped Megatron DDP and dropless alltoall without CUDA graphs")
    if (
        cfg.add_bias_linear
        or not cfg.gated_linear_unit
        or cfg.activation_func != F.silu
        or cfg.moe_apply_probs_on_input
        or cfg.moe_mlp_glu_interleave_size is not None
        or cfg.glu_linear_offset
        or cfg.activation_func_clamp_value
        or cfg.fp8
        or cfg.fp4
    ):
        raise ValueError("Replicas require standard bias-free SwiGLU with output weighting")
    width = cfg.num_moe_experts // size
    physical = copy.copy(cfg)
    physical.num_moe_experts = size * (width + 1)
    slots = list(range(rank * (width + 1), (rank + 1) * (width + 1)))
    native = [layer.token_dispatcher for layer in layers]
    dispatchers = [ReplicaDispatcher(width + 1, slots, physical, pg) for layer in layers]
    static = None if placement == "r3" else static_placements(placement, len(layers), size, width)
    finalize = cfg.finalize_model_grads_func

    def finish(*args, **kwargs):
        for layer, dispatcher in zip(layers, dispatchers, strict=True):
            if layer.token_dispatcher is dispatcher:
                dispatcher.replica.merge()
        return finalize(*args, **kwargs)

    cfg.finalize_model_grads_func = finish

    def prepare(data, forward_only):
        if forward_only:
            for layer, original in zip(layers, native, strict=True):
                layer.token_dispatcher = original
            return
        plans = static
        if plans is None:
            from .router_replay_utils import align_r3_router_replay_data, build_r3_replay_mask

            inputs = data["input_ids"]
            routes = align_r3_router_replay_data(data["routed_experts"], inputs)
            valid = build_r3_replay_mask(inputs, data["response_mask"]).values()
            device = layers[0].experts.linear_fc1.weight0.device
            counts = route_load(routes.values().to(device)[valid.to(device)], cfg.num_moe_experts, pg.ep)
            plans = [balance(load, size) for load in counts]
        for layer, dispatcher, original, plan in zip(layers, dispatchers, native, plans, strict=True):
            if not any(plan.numerator):
                layer.token_dispatcher = original
                continue
            experts = layer.experts
            replica = Replica(plan, width, pg.ep, experts.linear_fc1.weight0.device)
            name = f"weight{replica.local}"
            replica.prepare(getattr(experts.linear_fc1, name), getattr(experts.linear_fc2, name))
            dispatcher.replica = replica
            layer.token_dispatcher = dispatcher

    return prepare
