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


"""Stream paired FP32 AdamW moments through two page-aligned CPU buffers."""

import fcntl
import mmap
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import torch

from . import bf16_candidates as bf16


def _aligned_size(elements):
    # Each block stores m[0:n] followed by v[0:n]. Pad only the final disk sector.
    return (8 * elements + 4095) // 4096 * 4096


class SSDMoments:
    """One private scratch file per FSDP rank. Only the I/O worker seeks in it."""

    def __init__(self, directory, groups, keep_pct):
        self.chunk = bf16.CHUNK
        self.block_bytes = _aligned_size(self.chunk)
        self.blocks_by_param = {}
        self.size = self.retained = 0
        pct = keep_pct
        if not 0 <= pct <= 100:
            raise ValueError("moment_keep_pct must be between 0 and 100")
        # Place complete blocks at regular byte intervals, independent of access timing.
        total = 0
        for group in groups:
            for p in group["params"]:
                entries = []
                self.blocks_by_param[p] = entries
                size = bf16.local(p).numel()
                for start in range(0, size, self.chunk):
                    count = min(self.chunk, size - start)
                    total += 8 * count
                    keep = 100 * (self.retained + 4 * count) <= pct * total
                    if keep:
                        state = torch.empty(2 * count, dtype=torch.float32, device="cpu")
                        self.retained += 8 * count
                        entries.append((start, count, None, state))
                    else:
                        entries.append((start, count, self.size, None))
                        self.size += _aligned_size(count)

        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)
        fd = self.file.fileno()
        if sys.platform == "linux":
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
            if self.size:
                os.posix_fallocate(fd, 0, self.size)
        else:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self.file.truncate(self.size)
        self.buffers = [mmap.mmap(-1, self.block_bytes, flags=mmap.MAP_PRIVATE) for _ in range(2)]
        self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adamw-io")
        self.read_bytes = self.write_bytes = 0

    def _read(self, slot, offset, n, initialized):
        view = memoryview(self.buffers[slot])[: _aligned_size(n)]
        data = torch.frombuffer(view, dtype=torch.float32, count=2 * n)
        if initialized:
            self.file.seek(offset)
            if self.file.readinto(view) != len(view):
                raise OSError(f"Short AdamW moment read at {offset}")
            self.read_bytes += len(view)
        else:
            data.zero_()
        return view, data[:n], data[n:]

    def _write(self, offset, view):
        self.file.seek(offset)
        if self.file.write(view) != len(view):
            raise OSError(f"Short AdamW moment write at {offset}")
        self.write_bytes += len(view)

    def blocks(self, p, *, initialized, write):
        """Yield temporary moment views. A slot is reusable after its write completes."""
        entries = self.blocks_by_param[p]
        disk = [(n, offset) for _, n, offset, _ in entries if offset is not None]

        def fetch(i):
            if i < len(disk):
                n, offset = disk[i]
                return self.io.submit(self._read, i % 2, offset, n, initialized)

        pending = fetch(0)
        writes = []
        i = 0
        for start, n, offset, ram in entries:
            part = slice(start, start + n)
            if ram is not None:
                if not initialized:
                    ram.zero_()
                yield part, ram[:n], ram[n:]
                continue
            view, m, v = pending.result()
            i += 1
            # Count disk blocks only. The single worker writes a slot before reusing it.
            pending = fetch(i)
            yield part, m, v
            if write:
                writes.append(self.io.submit(self._write, offset, view))
        for future in writes:
            future.result()

    def close(self):
        self.io.shutdown(wait=True)
        self.file.close()
        self.buffers.clear()
        self.blocks_by_param.clear()
