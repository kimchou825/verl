# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import json
import logging
import math
import os
from time import perf_counter

from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.utils.profiler import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    """Synchronous PPO trainer
    1. Trainer and rollout are colocated
    2. Partial rollout is disabled
    """

    _early_release = False

    def on_init_end(self):
        self._early_release = self.config.actor_rollout_ref.actor.optim.get("optimizer") == "EarlyReleaseAdamW"
        if self._early_release:
            actor = self.config.actor_rollout_ref.actor
            if (
                actor.ppo_epochs != 1
                or self.config.data.train_batch_size != actor.ppo_mini_batch_size
                or self.parameter_sync_step != 1
            ):
                raise ValueError("EarlyReleaseAdamW requires one optimizer step per rollout")
        # update weights after loading checkpoint
        self.checkpoint_manager.update_weights(self.global_steps)

    def on_step_end(self):
        with marked_timer("update_weights", self.timing_raw, color="red"):
            # wake up all replicas to update weights
            self.checkpoint_manager.update_weights(self.global_steps)

        if self._early_release:
            self._sample["ready"] = perf_counter()
            print("policy_sample", json.dumps(self._sample), flush=True)
            if self.global_steps >= self.total_training_steps:
                with marked_timer("policy_drain", self.timing_raw):
                    self.actor_rollout_wg.finish_policy_updates()
                self._early_release = False

    def on_train_end(self):
        if self._early_release:
            self.actor_rollout_wg.finish_policy_updates()

    def step(self, metrics, timing_raw):
        # Generation is submitted in prepare_step, before replay_buffer.sample().
        begin = perf_counter()
        batch = super().step(metrics, timing_raw)
        if self._early_release:
            ends = sorted(tag["response_finished_at"] for tag in batch.tags if not tag.get("is_padding", False))
            self._sample = {
                "step": self.global_steps,
                "begin": begin,
                "count": len(ends),
                "t80": ends[math.ceil(0.8 * len(ends)) - 1],
                "end": ends[-1],
            }
        return batch

    def on_sample_end(self):
        # sleep all replicas to discard weights and kv cache
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()
