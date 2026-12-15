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

"""CPU AdamW with early BF16 policy publication for synchronous FSDP2 rollouts."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch
from torch.optim._functional import adamw

from .bf16_candidates import candidate_kernel, local, patch_shard, prepare_shard, reference_shard
from .peer_policy import PeerPolicy


class EarlyReleaseAdamW(torch.optim.AdamW):
    """Keep a BF16 rollout copy while a single CPU worker updates the FP32 master.

    The sync trainer consumes one snapshot per generation. It joins the worker
    before the next master read. The serial control uses the same BF16 export.
    """

    def __init__(self, params, lr, betas, weight_decay, eps=1e-8, *, execution="overlap", verify=True):
        super().__init__(
            params, lr=lr, betas=tuple(betas), weight_decay=weight_decay, eps=eps, foreach=False, fused=False
        )
        if execution not in ("serial", "overlap", "delta"):
            raise ValueError("execution must be serial, overlap or delta")
        self.overlap = execution != "serial"
        self.peer = PeerPolicy() if execution == "delta" else None
        self.verify = verify
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-adamw")
        self._update = None
        self._preparation = None
        self._policy = {}
        self._export = None
        self._stats = {}
        self._iteration = 0
        self.total_steps = -1

    @torch.inference_mode(False)
    @torch.no_grad()
    def rollout_weights(self, model):
        """Return stable sharded weights without reading an in-flight master."""
        if self._export is None:
            self._export = model.state_dict()
            for name, p in model.named_parameters(remove_duplicate=False):
                if name not in self._export:
                    raise ValueError(f"No FSDP state_dict entry for {name}")
                if p not in self._policy:
                    if local(p).dtype != torch.float32 or local(p).device.type != "cpu":
                        raise ValueError("EarlyReleaseAdamW requires FP32 CPU shards")
                    if self.peer is not None:
                        self._policy[p] = self.peer.seed(p)
                    else:
                        policy = torch.empty_like(
                            p.detach(),
                            dtype=torch.bfloat16,
                            memory_format=torch.contiguous_format,
                            pin_memory=local(p).is_pinned(),
                        )
                        self._policy[p] = policy.copy_(p.detach())
                self._export[name] = self.peer.full[p] if self.peer is not None else self._policy[p]
        if self.peer is not None and self.verify:
            self.wait_for_master()
            self.peer.verify(self._iteration)
        # Weight sync follows the scheduler, so these are the next step's hyperparameters.
        last_update = self.total_steps > 0 and self._iteration >= self.total_steps
        if self.overlap and self._preparation is None and not last_update:
            self._preparation = self._worker.submit(self._prepare)
        return self._export.copy()

    @torch.no_grad()
    def _prepare(self):
        candidate_kernel()
        start = perf_counter()
        packed = {}
        fused_s = reference_s = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if self.verify:
                    begin = perf_counter()
                packed[p] = prepare_shard(p, state, group)
                if self.verify:
                    split = perf_counter()
                    reference = reference_shard(p, state, group)
                    end = perf_counter()
                    fused_s += split - begin
                    reference_s += end - split
                    for actual, expected in zip(packed[p], reference, strict=True):
                        for name, tensor in vars(actual).items():
                            if not torch.equal(tensor.view(torch.int32), getattr(expected, name).view(torch.int32)):
                                raise RuntimeError(
                                    f"Packed {name} differs from the reference at update {self._iteration + 1}"
                                )
                    del reference
        timings = {"fused_s": fused_s, "reference_s": reference_s} if self.verify else {}
        return packed, start, perf_counter(), timings

    @torch.no_grad()
    def step(self, closure=None):
        """Publish from clipped gradients. The worker owns references until completion."""
        if closure is not None:
            raise ValueError("EarlyReleaseAdamW requires precomputed gradients")
        if self._export is None:
            raise RuntimeError("Synchronize the initial BF16 policy before the first update")
        self.wait_for_master()
        self._iteration += 1
        start = perf_counter()
        if self.overlap:
            if self._preparation is None:
                raise RuntimeError("Expected one optimizer step per synchronous rollout")
            packed, prepare_start, prepare_end, timings = self._preparation.result()
            self._preparation = None
        ready = perf_counter()
        jobs = []
        candidates = elements = 0
        for group in self.param_groups:
            options = {k: group[k] for k in ("lr", "weight_decay", "eps")}
            options["beta1"], options["beta2"] = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                n = int(state["step"].item()) if state else 0
                grad = local(p.grad).detach()
                if self.overlap:
                    blocks = packed.pop(p)
                    changes = self.peer.changes[p] if self.peer is not None else None
                    patch_shard(local(self._policy[p]), blocks, grad, n, group, changes)
                    candidates += sum(block.indices.numel() for block in blocks)
                elements += grad.numel()
                jobs.append((p, grad, state, options))
        if not self.overlap:
            self._stats = self._update_master(jobs)
            for p, snapshot in self._policy.items():
                local(snapshot).copy_(local(p))
            self._stats.update({"serial_s": perf_counter() - start, "optimizer_start": start})
            return
        self._stats = {
            "optimizer_start": start,
            **timings,
            "prepare_start": prepare_start,
            "prepare_end": prepare_end,
            "prepare_s": prepare_end - prepare_start,
            "prepare_wait_s": ready - start,
            "publish_s": perf_counter() - ready,
            "candidates": candidates,
            "elements": elements,
        }
        self._update = self._worker.submit(self._update_master, jobs)
        if self.peer is not None:
            self.peer.exchange(self._iteration)

    @torch.no_grad()
    def _update_master(self, jobs):
        """Run one dense AdamW update per shard with no collectives or scheduler reads."""
        start = perf_counter()
        for p, grad, state, options in jobs:
            if not state:
                state["step"] = torch.tensor(0.0, device="cpu")
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            adamw(
                [local(p)],
                [grad],
                [local(state["exp_avg"])],
                [local(state["exp_avg_sq"])],
                [],
                [state["step"]],
                amsgrad=False,
                maximize=False,
                fused=False,
                foreach=False,
                **options,
            )
        updated = perf_counter()
        if self.verify and self.overlap:
            for p, snapshot in self._policy.items():
                actual = local(p).bfloat16().view(torch.int16)
                if not torch.equal(actual, local(snapshot).view(torch.int16)):
                    raise RuntimeError(f"Published BF16 differs from full AdamW at update {self._iteration}")
        return {
            "master_start": start,
            "master_end": updated,
            "master_s": updated - start,
            "verify_s": perf_counter() - updated,
        }

    def wait_for_master(self):
        """Propagate background failures before reusing the model or checkpointing."""
        if self._update is not None:
            start = perf_counter()
            self._stats.update(self._update.result())
            self._stats["master_wait_s"] = perf_counter() - start
            self._update = None
        if self._stats:
            print("policy_release", json.dumps({"update": self._iteration, **self._stats}), flush=True)
            self._stats = {}

    def reset_policy(self):
        """Drop derived data before checkpoint restore."""
        if self._preparation is not None and self._preparation.cancel():
            self._preparation = None
        self.wait_for_master()
        if self._preparation is not None:
            self._preparation.result()
            self._preparation = None
        if self.peer is not None:
            self.peer.clear()
        self._policy.clear()
        self._export = None

    def close(self):
        """Drain the final update and release staging storage."""
        try:
            self.reset_policy()
        finally:
            self._worker.shutdown(wait=True)
