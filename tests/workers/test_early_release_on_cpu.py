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

"""CPU parity and ordering tests for synchronous GRPO policy publication."""

from copy import deepcopy
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.workers.engine.fsdp import bf16_candidates
from verl.workers.engine.fsdp.early_release import EarlyReleaseAdamW

OPTIONS = {"lr": 1e-6, "betas": (0.9, 0.999), "weight_decay": 0.01}


def make_optimizer(model, execution="overlap"):
    return EarlyReleaseAdamW(model.parameters(), **OPTIONS, execution=execution)


@pytest.mark.parametrize("step", [0, 1, 99])
def test_fused_candidates_match_reference_across_tiles_and_chunks(step, monkeypatch):
    monkeypatch.setattr(bf16_candidates, "CHUNK", 131072)
    rng = torch.Generator().manual_seed(111)
    weight = torch.randn(131072 + 31, generator=rng) * 0.02
    weight[:4] = torch.tensor([0.0, -0.0, 2**-7, -(2**-7)])
    # Values at and around BF16 rounding midpoints, including a tile boundary.
    midpoint = 2**-6 + 2**-14
    weight[32760:32777] = midpoint + torch.arange(-8, 9) * (2**-29)
    weight[131070:131074] = torch.tensor([midpoint, -midpoint, 1e-9, -1e-9])
    state = {}
    if step:
        state = {
            "step": torch.tensor(float(step)),
            "exp_avg": torch.randn(weight.shape, generator=rng) * 1e-4,
            "exp_avg_sq": torch.rand(weight.shape, generator=rng) * 1e-8,
        }
    group = {**OPTIONS, "eps": 1e-8}
    packed = bf16_candidates.prepare_shard(weight, state, group)
    reference = bf16_candidates.reference_shard(weight, state, group)
    assert len(packed) == 2
    for actual, expected in zip(packed, reference, strict=True):
        for name, value in vars(actual).items():
            assert torch.equal(value.view(torch.int32), getattr(expected, name).view(torch.int32))


@pytest.mark.parametrize("execution", ["serial", "overlap"])
def test_matches_dense_across_steps_and_scheduler(execution, monkeypatch):
    monkeypatch.setattr(bf16_candidates, "CHUNK", 512)
    model = torch.nn.Linear(65, 31)
    with torch.no_grad():
        model.weight[0, :4] = torch.tensor([0.010009765625, 0.010009765625 + 2**-15 - 2e-7, 0, -1e-7])
    reference = deepcopy(model)
    dense = torch.optim.AdamW(reference.parameters(), **OPTIONS, foreach=False, fused=False)
    optimizer = make_optimizer(model, execution)
    rng = torch.Generator().manual_seed(42)
    with torch.inference_mode():
        snapshot = optimizer.rollout_weights(model)
    assert snapshot["weight"].data_ptr() != model.weight.data_ptr()
    try:
        for i in range(12):
            optimizer.wait_for_master()
            for p, q in zip(model.parameters(), reference.parameters(), strict=True):
                if i == 2 and p is model.bias:
                    continue
                p.grad = torch.randn(p.shape, generator=rng)
                if p is model.weight:
                    p.grad[0, :4] = -1.0
                q.grad = p.grad.clone()
            for module in (model, reference):
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            dense.step()
            dense.zero_grad()
            for opt in (dense, optimizer):
                opt.param_groups[0]["lr"] = (i + 1) * 1e-6
            snapshot = optimizer.rollout_weights(model)
            for name, expected in reference.named_parameters():
                assert torch.equal(snapshot[name].view(torch.int16), expected.bfloat16().view(torch.int16))
            optimizer.wait_for_master()
            for p, q in zip(model.parameters(), reference.parameters(), strict=True):
                assert torch.equal(p, q)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    assert torch.equal(optimizer.state[p][key], dense.state[q][key])
    finally:
        optimizer.close()


def test_rollout_can_read_while_adamw_is_blocked(monkeypatch):
    model = torch.nn.Linear(8, 4, bias=False)
    model.weight.data.zero_()
    optimizer = make_optimizer(model)
    entered, release = Event(), Event()
    full = optimizer._update_master

    def blocked(jobs):
        entered.set()
        assert release.wait(10)
        return full(jobs)

    monkeypatch.setattr(optimizer, "_update_master", blocked)
    try:
        optimizer.rollout_weights(model)
        model.weight.grad = torch.ones_like(model.weight)
        optimizer.step()
        assert entered.wait(10)
        optimizer.zero_grad()
        optimizer.param_groups[0]["lr"] = 0.1
        policy = optimizer.rollout_weights(model)["weight"]
        assert not model.weight.any()
        assert (policy == torch.tensor(-1e-6).bfloat16()).all()
    finally:
        release.set()
        optimizer.close()
    assert torch.equal(model.weight.bfloat16(), policy)


def test_failure_is_raised_on_drain(monkeypatch):
    model = torch.nn.Linear(4, 2)
    optimizer = make_optimizer(model)
    optimizer.rollout_weights(model)
    model.weight.grad = torch.ones_like(model.weight)

    def fail(jobs):
        raise ArithmeticError("CPU update failed")

    monkeypatch.setattr(optimizer, "_update_master", fail)
    optimizer.step()
    with pytest.raises(ArithmeticError, match="CPU update failed"):
        optimizer.close()


def test_resume_drops_old_snapshot_and_candidates():
    model = torch.nn.Linear(16, 8)
    optimizer = make_optimizer(model)
    optimizer.rollout_weights(model)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    optimizer.reset_policy()
    model.weight.data.fill_(0.25)
    try:
        policy = optimizer.rollout_weights(model)
        assert (policy["weight"] == 0.25).all()
        model.weight.grad.fill_(-1.0)
        optimizer.step()
    finally:
        optimizer.close()


def test_fsdp2_shard_preserves_layout_and_master(tmp_path, monkeypatch):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from verl.workers.config.optimizer import FSDPOptimizerConfig
    from verl.workers.engine.fsdp import transformer_impl

    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    if dist.is_initialized():
        pytest.skip("This test owns its single-rank CPU process group")
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        model = torch.nn.Linear(64, 16)
        baseline = deepcopy(model)
        mesh = init_device_mesh("cpu", (1,))
        fully_shard(model, mesh=mesh)
        engine = transformer_impl.FSDPEngine.__new__(transformer_impl.FSDPEngine)
        engine.module = model
        engine._uses_fsdp2_cpu_offload_policy = True
        engine._is_offload_param = engine._is_lora = False
        engine._autocast_dtype = torch.bfloat16
        engine._rollout_weight_quantizer = None
        engine.model_config = SimpleNamespace(lora={}, hf_config=SimpleNamespace(model_type="qwen2"))
        engine.optimizer_config = FSDPOptimizerConfig(
            optimizer="EarlyReleaseAdamW",
            total_training_steps=3,
            optimizer_impl="verl.workers.engine.fsdp.early_release",
            **OPTIONS,
        )
        engine.optimizer = opt = engine._build_optimizer(model)
        dense = torch.optim.AdamW(baseline.parameters(), **OPTIONS, foreach=False, fused=False)
        try:
            dict(engine.get_per_tensor_param()[0])
            for _ in range(3):
                opt.wait_for_master()
                x = torch.randn((5, 64))
                model(x).sum().backward()
                baseline(x).sum().backward()
                opt.step()
                opt.zero_grad()
                dense.step()
                dense.zero_grad()
                policy = dict(engine.get_per_tensor_param()[0])
                shards = {key: value for key, value, _ in engine.get_per_tensor_param_shard()[0]}
                for name, ref in baseline.named_parameters():
                    assert policy[name].dtype == torch.bfloat16
                    assert torch.equal(policy[name], ref.bfloat16())
                    assert torch.equal(shards[name], ref.bfloat16().flatten())
                engine._wait_for_master()
                checkpoint = dict(engine._get_hf_export_per_tensor_param()[0])
                for name, ref in baseline.named_parameters():
                    assert checkpoint[name].dtype == torch.float32
                    assert torch.equal(checkpoint[name], ref)
                for p, ref in zip(model.parameters(), baseline.parameters(), strict=True):
                    assert torch.equal(p.full_tensor(), ref)
                    for key in ("exp_avg", "exp_avg_sq"):
                        assert torch.equal(opt.state[p][key].full_tensor(), dense.state[ref][key])
            assert opt._preparation is None
        finally:
            opt.close()
    finally:
        dist.destroy_process_group()


def test_sync_trainer_tail_and_final_drain(monkeypatch, capsys):
    import json

    from omegaconf import OmegaConf

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    actor = {"optim": {"optimizer": "EarlyReleaseAdamW"}, "ppo_mini_batch_size": 4, "ppo_epochs": 1}
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"actor": actor}, "data": {"train_batch_size": 4}})
    trainer.global_steps = 0
    trainer.parameter_sync_step = trainer.total_training_steps = 1
    trainer.timing_raw = {}
    trainer.checkpoint_manager = Mock()
    trainer.actor_rollout_wg = Mock()
    trainer.on_init_end()
    trainer.global_steps = 1
    tags = [{"response_finished_at": i} for i in range(32, 0, -1)] + [{"is_padding": True}]
    monkeypatch.setattr(PPOTrainer, "step", lambda *args: SimpleNamespace(tags=tags))
    trainer.step({}, {})
    trainer.on_step_end()
    trainer.on_train_end()
    trainer.actor_rollout_wg.finish_policy_updates.assert_called_once()
    assert "policy_drain" in trainer.timing_raw
    sample = json.loads(capsys.readouterr().out.split("policy_sample ")[1])
    assert (sample["count"], sample["t80"], sample["end"]) == (32, 26, 32)


def test_summary_uses_previous_update_and_current_preparation():
    from examples.grpo_trainer.summarize_early_release import summarize
    from verl.utils.logger.aggregate_logger import concat_dict_to_str

    lines = [
        'policy_sample {"step":1,"count":32,"begin":1,"t80":3,"end":4,"ready":9}',
        'policy_sample {"step":2,"count":32,"begin":10,"t80":15,"end":20,"ready":29}',
        'policy_release {"update":2,"optimizer_start":24,"master_start":25,"master_end":28,'
        '"prepare_start":17,"prepare_end":22}',
        'policy_release {"update":1,"optimizer_start":7,"master_start":8,"master_end":17}',
    ]
    lines.extend(concat_dict_to_str({"timing_s/step": 8.1, "perf/time_per_step": 8.1}, i) for i in [1, 2])
    first, second = summarize(lines)
    assert first["cycle_s"] == 9
    assert first["timing_s/step"] == 8.1
    assert second["optimizer_to_ready_s"] == 5
    assert second["master_during_sample_s"] == 7
    assert second["master_during_tail_s"] == 2
    assert second["prepare_during_tail_s"] == 3


def test_peer_patch_preserves_bf16_bits_and_chunk_offsets():
    kernel = bf16_candidates.candidate_kernel()
    offset = 65537
    policy = torch.zeros(offset + 66000, dtype=torch.bfloat16)
    peer = policy.clone()
    idx = torch.arange(66000, dtype=torch.int32)
    new = torch.ones(len(idx), dtype=torch.bfloat16)
    new[::2] = 0.0
    new[4] = -0.0
    patch = kernel.publish(policy, idx, new, offset)
    assert patch.shape == (33001, 3)
    kernel.apply_peer(peer, patch)
    assert torch.equal(peer.view(torch.int16), policy.view(torch.int16))
    assert torch.equal(peer[offset:].view(torch.int16), new.view(torch.int16))
    assert kernel.publish(policy, idx, new, offset).numel() == 0
