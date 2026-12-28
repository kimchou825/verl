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

"""Coalesce consecutive layers in a separate NCCL group. The caller fences each consumer."""

from collections import defaultdict

import torch
import torch.distributed as dist


def batch(links, start, end):
    source = []
    target = []
    for i in range(start, end):
        tx, rx, slots = links[i]
        if tx is None:
            continue
        peers = [j for j, n in enumerate(tx) if n]
        source.extend((j, i, k) for j, k in zip(peers, slots, strict=True))
        target.extend((j, i, -1) for j, n in enumerate(rx) if n)

    def pack(items):
        counts = [0] * 16
        for rank, _, _ in items:
            counts[rank] += 1
        return counts, [(i, k) for _, i, k in sorted(items)]

    return pack(source), pack(target)


class Pipeline:
    def __init__(self, weights, links, group, stream):
        self.weights = weights
        self.group = group
        self.stream = stream
        self.buckets = [batch(links, i, min(i + 4, len(links))) for i in range(0, len(links), 4)]
        self.pending = [2 * min(len(links) - i, 4) for i in range(0, len(links), 4)]
        self.hooks = []
        self.events = []
        self.refresh = []
        self.merge = []
        self.finished = []
        self.traffic = [0, 0]
        for i, pair in enumerate(weights):
            for w in pair:
                self.hooks.append(w.register_post_accumulate_grad_hook(lambda t, b=i // 4: self.ready(b)))

    @torch.no_grad()
    def run(self, b, reverse):
        send, recv = self.buckets[b]
        if reverse:
            send, recv = recv, send
        tx, src = send
        rx, dest = recv
        with torch.cuda.stream(self.stream):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for proj in (0, 1):

                def get(i, k, proj=proj):
                    w = self.weights[i][proj]
                    return w.grad[k] if reverse else w[k]

                template = self.weights[0][proj]
                dtype = torch.float32 if reverse else template.dtype
                buf = (
                    torch.stack([get(i, k) for i, k in src]).to(dtype)
                    if src
                    else template.new_empty((0, *template.shape[1:]), dtype=dtype)
                )
                result = buf.new_empty((len(dest), *buf.shape[1:]))
                self.traffic[int(reverse)] += buf.nbytes
                dist.all_to_all_single(result, buf, rx, tx, group=self.group)
                if reverse:
                    sums = defaultdict(list)
                    for key, g in zip(dest, result.unbind(), strict=True):
                        sums[key].append(g)
                    for (i, k), terms in sums.items():
                        v = get(i, k)
                        total = v.float()
                        for t in terms:
                            total.add_(t)
                        v.copy_(total)
                else:
                    for (i, k), z in zip(dest, result.unbind(), strict=True):
                        get(i, k).copy_(z)
            end.record()
        (self.merge if reverse else self.refresh).append((begin, end))
        return end

    def begin(self):
        self.stream.wait_stream(torch.cuda.current_stream())
        self.events.append(self.run(0, False))

    def pre(self, i):
        if i % 4 == 0:
            b = i // 4
            torch.cuda.current_stream().wait_event(self.events[b])
            if b + 1 < len(self.buckets):
                self.events.append(self.run(b + 1, False))

    def ready(self, b):
        self.pending[b] -= 1
        if self.pending[b] == 0:
            self.stream.wait_stream(torch.cuda.current_stream())
            self.run(b, True)
            self.finished.append(b)

    def finish(self):
        assert not any(self.pending) and self.finished == list(reversed(range(len(self.buckets))))
        torch.cuda.current_stream().wait_stream(self.stream)
        for hook in self.hooks:
            hook.remove()

    def details(self):
        return dict(
            refresh_active=sum(x.elapsed_time(y) for x, y in self.refresh),
            merge_active=sum(x.elapsed_time(y) for x, y in self.merge),
            refresh_bytes=self.traffic[0],
            merge_bytes=self.traffic[1],
        )
