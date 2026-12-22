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

"""Keep full IPC weight reloads consistent with vLLM's active EPLB layout."""

import torch


def expand_fused_experts(weights, model):
    # The vLLM 0.34 per-expert loader fills aliases, but its stacked loader
    # enumerates the input rows directly as physical slots.
    logical = model.num_logical_experts
    extra = model.num_redundant_experts
    for name, weight in weights:
        if (
            extra
            and weight.ndim == 3
            and name.endswith(
                (
                    ".experts.gate_up_proj",
                    ".experts.down_proj",
                    ".experts.gate_up_proj.weight",
                    ".experts.down_proj.weight",
                )
            )
        ):
            if weight.shape[0] != logical:
                raise ValueError(f"Expected {logical} logical experts in {name}, got {weight.shape[0]}")
            indices = torch.arange(extra, device=weight.device) % logical
            weight = torch.cat((weight, weight.index_select(0, indices)))
        yield name, weight


def restore_placement(state):
    from vllm.distributed import get_ep_group
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace

    for entry in state.model_states.values():
        model = entry.model
        initial = state.build_initial_global_physical_to_logical_map(
            model.num_logical_experts, model.num_redundant_experts
        )
        current = entry.physical_to_logical_map
        loaded = torch.tensor(initial, device=current.device, dtype=current.dtype).expand_as(current)
        if not torch.equal(loaded, current):
            rearrange_expert_weights_inplace(
                loaded,
                current,
                model.expert_weights,
                entry.expert_buffer,
                get_ep_group().device_group,
                entry.communicator,
            )
