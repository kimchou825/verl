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

"""DeepSpeed CPUAdam timing control for the FSDP2 CPU-offload experiment."""

import torch
from deepspeed.ops.adam import DeepSpeedCPUAdam

from verl.workers.engine.fsdp.bf16_candidates import local


class ShardedCPUAdam(DeepSpeedCPUAdam):
    """Give the native CPU kernel tensor storage instead of DTensor handles."""

    def __init__(self, params, **kwargs):
        self.shards = list(params)
        views = [local(p).detach() for p in self.shards]
        super().__init__(views, adamw_mode=True, **kwargs)

    @torch.no_grad()
    def step(self, closure=None):
        """Bind the current FSDP gradients without copying the CPU shards."""
        for view, param in zip(self.param_groups[0]["params"], self.shards, strict=True):
            view.grad = local(param.grad) if param.grad is not None else None
        return super().step(closure)

    def zero_grad(self, set_to_none=True):
        """Release both references to each local gradient after the update."""
        super().zero_grad(set_to_none=set_to_none)
        if set_to_none:
            for param in self.shards:
                param.grad = None
