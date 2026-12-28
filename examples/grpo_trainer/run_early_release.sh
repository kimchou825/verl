#!/usr/bin/env bash
# Run from the veRL checkout in an environment with its FSDP and vLLM dependencies.
set -euo pipefail
mode=${1:?Choose a training mode from early_release.md}
shift
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${THREADS:-16}
optim=actor_rollout_ref.actor.optim
options=(actor_rollout_ref.actor.strategy=fsdp2)
case "$mode" in
    native) export OMP_NUM_THREADS=1 ;;
    tuned) ;;
    cpuadam)
        options+=("$optim.optimizer_impl=examples.grpo_trainer.early_release_cpu_adam"
                  "$optim.optimizer=ShardedCPUAdam") ;;
    serial|verify|overlap|delta|verify_delta|shared|verify_shared|ssd_delta|verify_ssd_delta|ssd_shared|verify_ssd_shared)
        execution=overlap
        verify=false
        extra=
        if [[ $mode == serial ]]; then execution=serial; fi
        if [[ $mode == *delta ]]; then execution=delta; fi
        if [[ $mode == verify* ]]; then verify=true; fi
        if [[ $mode == *shared ]]; then
            extra=",shared_policy:true"
            case "${PUBLISH:-early}" in
                early) ;;
                full) execution=serial ;;
                *) echo "PUBLISH must be early or full" >&2; exit 2 ;;
            esac
        fi
        if [[ $mode == *ssd_* ]]; then
            : "${MOMENT_DIR:?Set MOMENT_DIR to a writable local SSD directory on every worker}"
            extra+=",moment_dir:'$MOMENT_DIR',moment_keep_pct:${KEEP_PCT:-0}"
        fi
        options+=("$optim.optimizer_impl=verl.workers.engine.fsdp.early_release"
                  "$optim.optimizer=EarlyReleaseAdamW"
                  "$optim.override_optimizer_config={execution:$execution,verify:$verify$extra}") ;;
    *) echo "Unknown experiment mode: $mode" >&2; exit 2 ;;
esac
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export RAY_DEDUP_LOGS=0
: "${MODEL_PATH:?Set MODEL_PATH to Qwen2.5-7B-Instruct}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the veRL GSM8K training parquet}"
: "${TEST_FILE:?Set TEST_FILE to the veRL GSM8K test parquet}"
# Keep the PPO batch and mini-batch equal: each rollout publishes exactly one update.
export TRAIN_BATCH_SIZE=4 PPO_MINI_BATCH_SIZE=4 ROLLOUT_N=8 ROLLOUT_TP=1
export NNODES=1 NGPUS_PER_NODE=1 MAX_PROMPT_LENGTH=512 MAX_RESPONSE_LENGTH=2048
export ACTOR_LR=1e-6 ENTROPY_COEFF=0 KL_LOSS_COEF=0.001
export VERL_USE_UV=${VERL_USE_UV:-0} INFER_BACKEND=vllm ROLLOUT_GPU_MEM_UTIL=0.6
export PROJECT_NAME=policy_release EXPERIMENT_NAME="grpo_$mode"
export SAVE_FREQ=-1 TEST_FREQ=-1 TOTAL_EPOCHS=100
bash examples/grpo_trainer/run_qwen3_4b_fsdp.sh \
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRAINING_WORKER_OMP_NUM_THREADS='$OMP_NUM_THREADS'" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS='$OMP_NUM_THREADS'" \
    actor_rollout_ref.actor.fsdp_config.offload_policy=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
    trainer.v1.trainer_mode=sync trainer.resume_mode=disable \
    trainer.val_before_train=False 'trainer.logger=[console]' \
    trainer.total_training_steps="${STEPS:-10}" \
    "${options[@]}" "$@"
