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

"""Map token assignments to saved physical slots with source-aware quotas."""

import itertools

import numpy as np


def _quotas(counts, layout):
    """Match opposing requests, then draw residual traffic into each card's spare capacity."""
    ep, width = layout.shape
    half = ep // 2
    rank = np.arange(ep)
    experts = counts.shape[1]
    ids = layout.ravel()
    groups = [[] for _ in range(experts)]
    for slot, e in enumerate(ids):
        if e >= 0:
            groups[e].append(slot)
    owner = np.array(
        [[next((s for s in slots if s // width == r), slots[r % len(slots)]) for slots in groups] for r in range(ep)]
    )
    old = np.zeros((ep, ids.size), dtype=np.int64)
    old[rank[:, None], owner] = counts
    load = old.sum(0).reshape(ep, width).sum(1)
    slack = load.max() - load
    cross = counts * (owner // (half * width) != rank[:, None] // half)
    deficit = cross[:half].sum(0) - cross[half:].sum(0)
    sign = np.repeat([1, -1], half * width)
    demand = np.where(ids >= 0, np.maximum(0, sign * deficit[ids]), 0).reshape(ep, width)
    budget = (demand * slack[:, None] // np.maximum(slack, demand.sum(1))[:, None].clip(min=1)).ravel()
    paired = old.copy()
    quota = old.copy()
    for e, slots in enumerate(groups):
        if len(slots) == 1:
            continue
        for begin, other in ((0, half), (half, 0)):
            src = np.arange(begin, begin + half)
            opp = np.arange(other, other + half)
            near = [s for s in slots if s // width // half == begin // half]
            if not near or not cross[src, e].any():
                continue
            caps = np.r_[cross[opp, e], budget[near]]
            targets = np.r_[owner[opp, e], near]
            ends = caps.cumsum()
            requests = cross[src, e]
            edge = requests.cumsum()
            transfers = (
                np.minimum(edge[:, None], ends[None, :])
                - np.maximum((edge - requests)[:, None], (ends - caps)[None, :])
            ).clip(min=0)
            for out, stop in ((paired, half), (quota, len(caps))):
                moved = transfers[:, :stop]
                out[src, owner[src, e]] -= moved.sum(1)
                np.add.at(out, (src[:, None], targets[None, :stop]), moved)
    assert np.array_equal(paired.sum(0), old.sum(0))
    assert quota.min() >= 0 and not quota[:, ids < 0].any()
    assert np.array_equal(quota.sum(1), counts.sum(1))
    assigned = np.zeros_like(counts)
    live = ids >= 0
    np.add.at(assigned, (rank[:, None], ids[None, live]), quota[:, live])
    assert np.array_equal(assigned, counts)
    return paired, quota


def histogram(layer, boundaries, experts):
    return np.stack([np.bincount(layer[a:b].ravel(), minlength=experts) for a, b in itertools.pairwise(boundaries)])


def refill_slots(routes, boundaries, active, experts):
    """Keep branch order while routing each occurrence to the next slot with remaining quota."""
    result = np.empty(routes.shape, dtype=np.uint16)
    for i, layout in enumerate(active):
        layer = routes[:, i]
        _, quota = _quotas(histogram(layer, boundaries, experts), layout)
        ids = layout.ravel()
        physical = np.argsort(ids, kind="stable")
        for rank, (a, b) in enumerate(itertools.pairwise(boundaries)):
            values = layer[a:b].ravel()
            order = np.argsort(values, kind="stable")
            slots = np.empty(len(order), dtype=np.uint16)
            slots[order] = np.repeat(physical, quota[rank, physical])
            assert np.array_equal(ids[slots], values)
            result[a:b, i] = slots.reshape(b - a, -1)
    return result
