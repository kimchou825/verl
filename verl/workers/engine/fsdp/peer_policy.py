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

"""Exchange the two halves of a BF16 policy while vLLM's weights are asleep."""

import json
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from .bf16_candidates import candidate_kernel, local


class PeerPolicy:
    """Keep the peer's last published shard contiguous with the local CPU shard."""

    def __init__(self):
        if dist.get_world_size() != 2:
            raise ValueError("Peer publication needs two FSDP ranks")
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.full = {}
        self.remote = {}
        self.changes = {}

    def clear(self):
        self.full.clear()
        self.remote.clear()
        self.changes.clear()

    def seed(self, param):
        if not isinstance(param, DTensor) or param.placements != (Shard(0),) or param.shape[0] % 2:
            raise ValueError("Peer publication needs equally sized Shard(0) parameters")
        shard = local(param).bfloat16().contiguous().to(self.device)
        full = torch.empty(param.shape, dtype=torch.bfloat16, pin_memory=True, device="cpu")
        gpu = torch.empty_like(full, device=self.device)
        dist.all_gather_into_tensor(gpu, shard)
        full.copy_(gpu)
        self.full[param] = full
        halves = full.chunk(2)
        self.remote[param] = halves[1 - self.rank]
        self.changes[param] = []
        return halves[self.rank]

    def exchange(self, step):
        """Send a count per parameter followed by the changed positions and values."""
        begin = perf_counter()
        counts = [sum(len(t) for t in parts) for parts in self.changes.values()]
        header = 2 * len(counts)
        total = sum(counts)
        packet = torch.empty(header + 3 * total, dtype=torch.int16, pin_memory=True)
        packet[:header].view(torch.int32).copy_(torch.tensor(counts, dtype=torch.int32))
        if total:
            parts = [t for group in self.changes.values() for t in group]
            torch.cat(parts, out=packet[header:].view(-1, 3))
            del parts
        for group in self.changes.values():
            group.clear()
        packed = perf_counter()

        other = 1 - self.rank
        size = torch.tensor([packet.numel()], device=self.device)
        sizes = torch.empty(2, dtype=torch.long, device=self.device)
        dist.all_gather_into_tensor(sizes, size)
        received = torch.empty(sizes[other].item(), dtype=packet.dtype, device=self.device)
        sent = packet.to(self.device, non_blocking=True)
        ops = [
            dist.P2POp(dist.isend, sent.view(torch.uint8), other),
            dist.P2POp(dist.irecv, received.view(torch.uint8), other),
        ]
        for op in dist.batch_isend_irecv(ops):
            op.wait()
        incoming = torch.empty_like(received, device="cpu", pin_memory=True)
        incoming.copy_(received)
        arrived = perf_counter()

        lengths = incoming[:header].view(torch.int32).tolist()
        records = incoming[header:].view(-1, 3).split(lengths)
        kernel = candidate_kernel()
        for target, patch in zip(self.remote.values(), records, strict=True):
            if len(patch):
                kernel.apply_peer(target, patch)
        done = perf_counter()
        stats = dict(
            rank=self.rank,
            update=step,
            changed=total,
            bytes_sent=packet.nbytes,
            pack_s=packed - begin,
            exchange_s=arrived - packed,
            apply_s=done - arrived,
        )
        print("policy_exchange", json.dumps(stats), flush=True)

    def verify(self, step):
        """Compare both halves of every export with a fresh dense gather after AdamW."""
        elements = 0
        for p, full in self.full.items():
            expected = p.detach().to(self.device).full_tensor().bfloat16().cpu()
            if not torch.equal(expected.view(torch.int16), full.view(torch.int16)):
                raise RuntimeError(f"Reconstructed BF16 policy differs from AdamW at update {step}")
            elements += full.numel()
        print("policy_checked", json.dumps(dict(rank=self.rank, update=step, elements=elements)), flush=True)
