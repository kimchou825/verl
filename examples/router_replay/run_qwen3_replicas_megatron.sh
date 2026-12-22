#!/usr/bin/env bash
# Single-node, eight-GPU synchronous GRPO. Run from the verl repository root.
set -euo pipefail
export CUDA_DEVICE_MAX_CONNECTIONS=1
variant=${1:?Choose baseline, actor, rollout or both}
shift
args=(model_engine=megatron)
case "$variant" in
    baseline|actor|rollout|both) ;;
    *) echo "Expected baseline, actor, rollout or both" >&2; exit 2 ;;
esac
if [[ "$variant" == actor || "$variant" == both ]]; then
    args+=("actor_rollout_ref.actor.megatron.expert_replica_placement=${PLACEMENT:-r3}")
    if [[ "${PLACEMENT:-r3}" == hcc || "${PLACEMENT:-r3}" == hcc_overlap ]]; then
        args+=(
            actor_rollout_ref.actor.megatron.optimizer_offload=False
            actor_rollout_ref.actor.megatron.param_offload=False
            actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2
            actor_rollout_ref.rollout.tensor_model_parallel_size=8
            actor_rollout_ref.rollout.data_parallel_size=1
            actor_rollout_ref.rollout.gpu_memory_utilization=0.27
            actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=flash
            actor_rollout_ref.model.use_fused_kernels=False
            trainer.total_training_steps=11
        )
    fi
fi
if [[ "$variant" == rollout || "$variant" == both ]]; then
    args+=(
        +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_eplb=True
        +actor_rollout_ref.rollout.engine_kwargs.vllm.eplb_config.num_redundant_experts=8
        +actor_rollout_ref.rollout.engine_kwargs.vllm.eplb_config.use_async=False
        +actor_rollout_ref.rollout.engine_kwargs.vllm.eplb_config.window_size=64
        +actor_rollout_ref.rollout.engine_kwargs.vllm.eplb_config.step_interval=128
    )
fi
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    data.train_files="${TRAIN_DATA_PATH:-$HOME/data/gsm8k/train.parquet}" \
    data.val_files="${TEST_DATA_PATH:-$HOME/data/gsm8k/test.parquet}" \
    data.train_batch_size=8 data.max_prompt_length=512 data.max_response_length=512 data.shuffle=False \
    actor_rollout_ref.model.path="${MODEL_PATH:-Qwen/Qwen3-30B-A3B}" \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False actor_rollout_ref.actor.megatron.router_replay.mode=R3 \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=8 \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 \
    actor_rollout_ref.actor.megatron.param_offload=True actor_rollout_ref.actor.megatron.optimizer_offload=True \
    +actor_rollout_ref.actor.megatron.override_ddp_config.overlap_grad_reduce=False \
    +actor_rollout_ref.actor.megatron.override_ddp_config.overlap_param_gather=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=alltoall \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_fusion=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=False \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.data_parallel_size=4 \
    actor_rollout_ref.rollout.expert_parallel_size=8 actor_rollout_ref.rollout.checkpoint_engine.backend=naive \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.total_training_steps=4 \
    trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable \
    trainer.project_name=expert_replicas trainer.experiment_name="$variant" 'trainer.logger=[console]' \
    "${args[@]}" "$@"
