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

"""Run with torchrun --standalone --nproc-per-node=2 tests/workers/engine/megatron/check_chunked_log_probs.py."""

import os
from unittest.mock import patch

import torch
import torch.distributed as dist
from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy

from verl.workers.engine.megatron.utils import chunked_log_probs as head


def check(device, shape, dtype, transposed=False):
    group = dist.group.WORLD
    width = shape[-1]
    generator = torch.Generator(device=device).manual_seed(105 + group.rank())
    logits = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    logits.mul_(5).div_(1.2)
    logits[0, 0, 0] = 80
    logits[0, 0, -1] = -80
    positions = torch.arange(logits.numel() // width, device=device).reshape(shape[:-1])
    labels = (positions * 5507 + 13) % (2 * width)
    edge = torch.tensor([0, width - 1, width, 2 * width - 1], device=device)
    labels.view(-1)[:4] = edge[: labels.numel()]
    seed = ((positions % 17).float() - 8) / 13
    if transposed:
        logits, labels, seed = [x.transpose(0, 1) for x in (logits, labels, seed)]
    logits.requires_grad_()

    reference = logits.detach().contiguous().clone().requires_grad_()
    temperature = torch.full_like(labels, 1.2, dtype=torch.float32)
    expected = -vocab_parallel_cross_entropy(
        reference.float() / temperature.contiguous().unsqueeze(-1),
        labels.contiguous(),
        tp_group=group,
    )
    (expected_grad,) = torch.autograd.grad(expected, reference, seed)
    del reference

    version = logits._version
    with (
        patch.object(head, "get_tensor_model_parallel_group", return_value=group),
        patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
    ):
        actual = head.low_memory_log_probs(logits, labels, temperature)
        assert [c.kwargs["op"] for c in reduce.call_args_list] == [
            dist.ReduceOp.MAX,
            dist.ReduceOp.SUM,
            dist.ReduceOp.SUM,
        ]
        (actual_grad,) = torch.autograd.grad(actual, logits, seed)
        assert reduce.call_count == 3
    assert logits._version == version
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    dist.barrier()
    if group.rank() == 0:
        print(
            f"PASS {tuple(logits.shape)} {dtype} logp and dlogits exact, reductions=3+0",
            flush=True,
        )


def main():
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        assert dist.get_world_size() == 2
        torch.use_deterministic_algorithms(True, warn_only=True)
        check(device, (1, 7, 127), torch.bfloat16)
        check(device, (1, 1025, 75968), torch.bfloat16)
        check(device, (2, 513, 769), torch.float32, transposed=True)
        check(device, (1, 512, 1024), torch.float16)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
