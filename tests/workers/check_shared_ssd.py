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

"""Run with torchrun --standalone --nproc-per-node=4 on a Linux host with a shared /dev/shm."""

import os
import tempfile

import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh

from verl.workers.engine.fsdp import bf16_candidates
from verl.workers.engine.fsdp.early_release import EarlyReleaseAdamW


def check(directory, pct, scheme, mesh):
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(12)
    ref = torch.nn.Linear(512, 1026)
    mod = torch.nn.Module()
    for name, param in ref.named_parameters():
        shard = distribute_tensor(param.detach(), mesh, [Shard(0)])
        mod.register_parameter(name, torch.nn.Parameter(shard))
    opts = dict(lr=1e-6, weight_decay=0.01, betas=(0.9, 0.999))
    oracle = torch.optim.AdamW(ref.parameters(), foreach=False, fused=False, **opts)
    opt = EarlyReleaseAdamW(
        mod.parameters(),
        execution=scheme,
        shared_policy=scheme != "delta",
        verify=True,
        moment_dir=directory,
        moment_keep_pct=pct,
        **opts,
    )
    opt.total_steps = 4
    opt.rollout_weights(mod)
    for step in range(4):
        if step == 2:
            checkpoint = opt.state_dict()
            opt._iteration = 0
            opt.load_state_dict(checkpoint)
            assert opt._iteration == step
            opt.rollout_weights(mod)
        for a, b in zip(ref.parameters(), mod.parameters(), strict=True):
            a.grad = torch.randn_like(a)
            b.grad = distribute_tensor(a.grad, mesh, [Shard(0)])
        oracle.step()
        opt.step()
        if step == 0:
            oracle.param_groups[0]["lr"] *= 0.5
            opt.param_groups[0]["lr"] *= 0.5
        out = opt.rollout_weights(mod)
        snapshot = opt.state_dict()["state"]
        for idx, (name, a) in enumerate(ref.named_parameters()):
            assert torch.equal(out[name].view(torch.int16), a.bfloat16().view(torch.int16))
            b = getattr(mod, name)
            assert torch.equal(a, b.full_tensor()), (pct, scheme, step, name)
            for field in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(snapshot[idx][field].full_tensor(), oracle.state[a][field]), (
                    pct,
                    scheme,
                    step,
                    name,
                    field,
                )
            assert snapshot[idx]["step"].item() == step + 1
    assert opt._ssd.read_bytes > 0 and opt._ssd.write_bytes > 0
    assert (opt._ssd.retained > 0) == (pct > 0)
    opt.close()
    dist.barrier()
    if not rank:
        print("PASS", world, pct, scheme, flush=True)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    bf16_candidates.CHUNK = 8192
    with tempfile.TemporaryDirectory(dir=os.environ.get("MOMENT_DIR")) as directory:
        for pct in (0, 25, 50, 70):
            for mode in ("serial", "overlap"):
                check(directory, pct, mode, mesh)
        check(directory, 50, "delta", mesh)
    dist.destroy_process_group()
