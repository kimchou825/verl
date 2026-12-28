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

"""Publish sparse BF16 updates to every full CPU policy replica in a flat FSDP job."""

import json
import os
import tempfile
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from .bf16_candidates import candidate_kernel, local


class PolicySnapshot:
    def verify(self, step):
        """Check every exported bit against a fresh dense gather after AdamW."""
        elements = 0
        for p, full in self.full.items():
            expected = p.detach().to(self.device).full_tensor().bfloat16().cpu()
            if not torch.equal(expected.view(torch.int16), full.view(torch.int16)):
                raise RuntimeError(f"Reconstructed BF16 policy differs from AdamW at update {step}")
            elements += full.numel()
        print(
            "policy_checked",
            json.dumps({"rank": self.rank, "update": step, "elements": elements}),
            flush=True,
        )


class PeerPolicy(PolicySnapshot):
    """Each FSDP rank owns one writable view and patches the other views by sender."""

    def __init__(self):
        self.world_size = dist.get_world_size()
        if self.world_size not in (2, 4, 8):
            raise ValueError("Peer publication requires 2, 4 or 8 FSDP ranks")
        self.rank = dist.get_rank()
        self.pinned = dist.get_backend() == "nccl"
        self.device = torch.device("cuda", torch.cuda.current_device()) if self.pinned else torch.device("cpu")
        self.full = {}
        self.remote = {r: [] for r in range(self.world_size) if r != self.rank}
        self.changes = {}

    def clear(self):
        self.full.clear()
        for targets in self.remote.values():
            targets.clear()
        self.changes.clear()

    def seed(self, param):
        """Gather once in world-rank order, then expose views in DTensor shard order."""
        if not isinstance(param, DTensor) or param.placements != (Shard(0),):
            raise ValueError("Peer publication requires Shard(0) DTensor parameters")
        ranks = param.device_mesh.mesh.tolist()
        world = self.world_size
        if sorted(ranks) != list(range(world)):
            raise ValueError("The FSDP mesh must cover every training rank exactly once")
        rows = (param.shape[0] + world - 1) // world
        full = torch.empty(param.shape, dtype=torch.bfloat16, pin_memory=self.pinned, device="cpu")
        parts = {r: full[i * rows : (i + 1) * rows] for i, r in enumerate(ranks)}
        shard = local(param).bfloat16().contiguous().to(self.device)
        if shard.shape != parts[self.rank].shape:
            raise ValueError("Local parameter shape does not match its FSDP shard")
        if param.shape[0] % world == 0 and ranks == list(range(world)):
            gathered = torch.empty_like(full, device=self.device)
            dist.all_gather_into_tensor(gathered, shard)
            full.copy_(gathered)
        else:
            # Shard(0) follows torch.chunk. Only the initial dense collective is padded.
            padded = shard.new_zeros((rows, *param.shape[1:]))
            padded[: len(shard)].copy_(shard)
            gathered = shard.new_empty((world * rows, *param.shape[1:]))
            dist.all_gather_into_tensor(gathered, padded)
            for rank, target in parts.items():
                target.copy_(gathered.narrow(0, rank * rows, len(target)))
        self.full[param] = full
        for rank, targets in self.remote.items():
            targets.append(parts[rank])
        self.changes[param] = []
        return parts[self.rank]

    def exchange(self, step):
        """Fan out each unpadded packet. Counts are int32, changes use six bytes each."""
        begin = perf_counter()
        counts = [sum(len(t) for t in parts) for parts in self.changes.values()]
        header = 2 * len(counts)
        total = sum(counts)
        packet = torch.empty(header + 3 * total, dtype=torch.int16, pin_memory=self.pinned, device="cpu")
        packet[:header].view(torch.int32).copy_(torch.tensor(counts, dtype=torch.int32, device="cpu"))
        if total:
            parts = [t for group in self.changes.values() for t in group]
            torch.cat(parts, out=packet[header:].view(-1, 3))
            del parts
        for group in self.changes.values():
            group.clear()
        packed = perf_counter()

        size = torch.tensor([packet.numel()], device=self.device)
        sizes = torch.empty(self.world_size, dtype=torch.long, device=self.device)
        dist.all_gather_into_tensor(sizes, size)
        sizes = sizes.tolist()
        sent = packet.to(self.device, non_blocking=True).view(torch.uint8)
        # Separate buffers keep each int32 count table aligned even after odd change counts.
        received = {r: torch.empty(sizes[r], dtype=packet.dtype, device=self.device) for r in self.remote}
        ops = []
        for rank, buffer in received.items():
            ops.append(dist.P2POp(dist.isend, sent, rank))
            ops.append(dist.P2POp(dist.irecv, buffer.view(torch.uint8), rank))
        for op in dist.batch_isend_irecv(ops):
            op.wait()
        if self.pinned:
            incoming = {r: torch.empty_like(buf, device="cpu", pin_memory=True) for r, buf in received.items()}
            for r, host in incoming.items():
                host.copy_(received[r], non_blocking=True)
            torch.cuda.current_stream().synchronize()
        else:
            incoming = received
        arrived = perf_counter()

        kernel = candidate_kernel()
        received_changes = 0
        for rank, buffer in incoming.items():
            lengths = buffer[:header].view(torch.int32).tolist()
            received_changes += sum(lengths)
            records = buffer[header:].view(-1, 3).split(lengths)
            for target, patch in zip(self.remote[rank], records, strict=True):
                if len(patch):
                    kernel.apply_peer(target, patch)
        done = perf_counter()
        stats = {
            "rank": self.rank,
            "world_size": self.world_size,
            "update": step,
            "changed": total,
            "received_changes": received_changes,
            "packet_bytes": packet.nbytes,
            "bytes_sent": packet.nbytes * len(self.remote),
            "bytes_received": sum(buf.nbytes for buf in incoming.values()),
            "pack_s": packed - begin,
            "exchange_s": arrived - packed,
            "apply_s": done - arrived,
        }
        print("policy_exchange", json.dumps(stats), flush=True)
        return stats


class SharedPolicy(PolicySnapshot):
    """One shared BF16 snapshot. Each FSDP rank only writes its own rows."""

    def __init__(self):
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.device = (
            torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
        )
        self.full = {}

    def allocate(self, parameters):
        elements = sum(p.numel() for p in parameters)
        path = [None]
        if self.rank == 0:
            fd, path[0] = tempfile.mkstemp(dir="/dev/shm", prefix="verl-policy-")
            os.close(fd)
        dist.broadcast_object_list(path, src=0)
        try:
            available = torch.tensor([int(os.path.exists(path[0]))], device=self.device)
            dist.all_reduce(available, op=dist.ReduceOp.MIN)
            if not available.item():
                raise ValueError("All shared policy ranks must share a single /dev/shm namespace")
            self.bank = torch.from_file(path[0], shared=True, size=elements, dtype=torch.bfloat16, device="cpu")
            dist.barrier()
        finally:
            if self.rank == 0:
                os.unlink(path[0])
        self.offset = 0

    @torch.no_grad()
    def seed(self, param):
        if not isinstance(param, DTensor) or param.placements != (Shard(0),):
            raise ValueError("BF16 publication requires Shard(0) DTensor parameters")
        ranks = param.device_mesh.mesh.tolist()
        if sorted(ranks) != list(range(self.world_size)):
            raise ValueError("FSDP shards must cover the single host")
        rows = (param.shape[0] + self.world_size - 1) // self.world_size
        part = ranks.index(self.rank)
        full = self.bank.narrow(0, self.offset, param.numel()).view(param.shape)
        self.full[param] = full
        self.offset += param.numel()
        owned = full[part * rows : (part + 1) * rows]
        shard = local(param)
        assert owned.shape == shard.shape
        owned.copy_(shard)
        return owned

    def exchange(self, step):
        # Each rank has finished all CPU writes to its disjoint rows before
        # entering the barrier. Readers consume this generation synchronously.
        assert self.offset == self.bank.numel()
        start = perf_counter()
        dist.barrier()
        print(
            "policy_shared",
            json.dumps(
                dict(
                    rank=self.rank,
                    update=step,
                    ready_s=perf_counter() - start,
                    elements=self.offset,
                )
            ),
            flush=True,
        )

    def clear(self):
        self.full.clear()
        self.bank = None
