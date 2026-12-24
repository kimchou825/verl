# Router Replay

Router Replay is an advanced routing replay functionality within the Verl framework designed for Mixture of Experts (MoE) models. It enables deterministic training by recording and replaying routing decisions, ensuring consistent model behavior across training runs.


## Key Features

### Multiple Operating Modes
- **`disabled`**: Router replay functionality is completely disabled
- **`R2`**: Standard router replay mode for recording and replaying routing decisions
- **`R3`**: Rollout-specific router replay mode optimized for reinforcement learning workflows

### Core Capabilities
- **Seamless Integration**: Works with reinforcement learning pipelines including PPO
- **Distributed Training Support**: Compatible with multi-GPU and multi-node training environments
- **Flexible Configuration**: Easy to configure via YAML files or command-line parameters

## Qwen3 training with resident expert replicas

The single-node Megatron example uses eight GPUs, expert parallelism of eight,
and one replica per layer on each rank. Set `MODEL_PATH`, `TRAIN_DATA_PATH`
and `TEST_DATA_PATH` to the model and GSM8K parquet files. Run from the
repository root.

```bash
PLACEMENT=hcc bash examples/router_replay/run_qwen3_replicas_megatron.sh actor
PLACEMENT=hcc_overlap bash examples/router_replay/run_qwen3_replicas_megatron.sh actor
```

Both modes use the logical top-k IDs captured during rollout. Placement uses
the mean assignment counts for prompt and response tokens since the previous
decision, skipping the final row of each sequence. On update 1 and every
10th update, the actor computes a layout. It keeps existing primary slots where
possible and transfers changed slots together with their FP32 weights and Adam
moments. Replica placement uses the original load divided by the current number
of instances, including the primary.

* `hcc` shares the replica gradient buffers for both projections across layers.
  Each backward pass returns the replica gradients to their owners and clears
  the buffers before the next layer uses them. With gradient accumulation this
  requires one exchange per layer per microbatch.
* `hcc_overlap` prefetches the next layer's replica weights on a separate
  stream. It alternates two gradient buffers per projection so each layer can
  return and clear its replica gradients while the preceding layer computes
  its backward pass. The next microbatch starts after the last merge.

Set `actor_rollout_ref.actor.megatron.expert_replica_grad_bucket_layers` to
`4` or `8` with `hcc_overlap` to exchange several adjacent layers at once.
The default `1` uses the layer-wise double buffer. Each larger group writes
directly into peer-ordered views of one bank while the previous bank is in
flight. Both projections are exchanged separately. For 48 layers a group of
4 or 8 needs 24 or 12 gradient all-to-alls per microbatch, respectively.
The two send banks hold twice the group size in layers of gradients.

For multi-layer buckets, set `actor_rollout_ref.actor.megatron.expert_replica_grad_schedule`
to choose when to issue the exchanges during backward:

* `ready` (default) sends both projections after all gradients in the group are ready.
* `fc2_early` sends FC2 when the last FC2 input gradient arrives and FC1 at group completion.
* `prev_layer` sends both as the next lower layer enters expert backward.
* `split` sends FC2 early and sends FC1 at that lower layer's backward entry.

The lowest group drains before the microbatch ends. Early FC2 requires a
separate FC2 module and immediate weight-gradient accumulation.

The actor waits for gradient transfers before clipping and the optimizer step.
Both modes keep the optimizer on the GPU. The example reserves a smaller
fraction of GPU memory for vLLM so its KV cache can wake up after training.

### Token permutation for resident experts

Set `actor_rollout_ref.actor.megatron.expert_replica_permutation` to select the
token ordering. This is independent of the timing of gradient exchanges.

| Mode | Ordering and gradient behavior |
| --- | --- |
| `logical` | Default. Group by logical expert ID, reorder for transport, then undo that reordering before accumulating outputs. |
| `gather` | Preserve logical order. Apply the inverse permutation to the gradient of each one-to-one row reordering. |
| `scatter` | Preserve logical order. Build the inverse by scattering consecutive row positions. |
| `both` | Use both the inverse gather and scatter optimizations. |
| `direct` | Pass the routing mask and scores in physical slot order to the native dispatcher. |
| `fused` | Use one Triton kernel to produce the physical mask and scores in expert-major storage on GPU. |

`direct` and `fused` remove the extra post-permute hidden-state gathers.
They preserve the selected logical experts but change the order in which a
token's expert outputs and input gradients are summed. BF16 updates can
therefore differ from `logical`. The inverse-gather backward applies only to
the one-to-one reordering, never to Megatron's original top-k token expansion.

## Configuration

### RouterReplayConfig Parameters

```yaml
router_replay:
  mode: "disabled"  # Available options: disabled, R2, R3
  record_file: null  # Path for recording routing decisions
  replay_file: null   # Path for replaying recorded decisions
```

## Quick Start Guide

The config path differs by engine: `actor.megatron.router_replay.mode` for the
Megatron engine, `actor.veomni.router_replay.mode` for the VeOmni engine.
Examples below use `<engine>` as a placeholder — substitute `megatron` or
`veomni`.

### Enabling R2 Mode

#### Configuration File Method
Add the following to your training configuration:

```yaml
actor:
  <engine>:
    router_replay:
      mode: "R2"
```

#### Command Line Method
Enable R2 mode via command-line parameters:

```bash
actor_rollout_ref.actor.<engine>.router_replay.mode="R2"
```

### Enabling R3 Mode

#### Configuration File Method
Configure both actor and rollout settings:

```yaml
actor:
  <engine>:
    router_replay:
      mode: "R3"

rollout:
  enable_rollout_routing_replay: True
```

#### Command Line Method
Enable R3 mode via command-line parameters:

```bash
actor_rollout_ref.actor.<engine>.router_replay.mode="R3"
actor_rollout_ref.rollout.enable_rollout_routing_replay=True
```

R3 mode requires the rollout backend to support returning router selection results. Currently, this functionality is being tested based on the vllm implementation at https://github.com/vllm-project/vllm/pull/28284 as well as bug fix at https://github.com/vllm-project/vllm/pull/33013 and SGLang implementation at https://github.com/sgl-project/sglang/commit/bed301a5acaa9577c9aa706468bdf242f6a43051.

#### Requirements (vLLM backend)

For **hybrid-attention MoE** models (e.g. Qwen3.5, whose Gated Delta Net linear +
periodic full-attention layout yields more than one KV-cache group), the routed-experts
capture path only produces a correctly-sized buffer starting from **vLLM `>= 0.22.0`**
(`pip install -U "vllm>=0.22.0"`). On older vLLM, verl now fails fast at startup with
an actionable error when `enable_rollout_routing_replay=True`, instead of crashing
later inside vLLM.

