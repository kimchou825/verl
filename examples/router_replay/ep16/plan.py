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

"""Source permutations for two-host replay of archived expert assignments."""

from types import SimpleNamespace

import numpy as np


def plan(slots, sizes, width, rank):
    """Make the sender expert-major and the receiver expert-, source-, then token-major."""
    ep = len(sizes)
    starts = np.r_[0, np.cumsum(sizes)]
    assert ep == 16 and starts[-1] == len(slots)
    assert 0 <= slots.min() and slots.max() < ep * width
    k = slots.shape[1]
    local = slots[starts[rank] : starts[rank + 1]].ravel()
    score = np.argsort(local, kind="stable")
    tokens, branch = np.nonzero(slots // width == rank)
    source = np.searchsorted(starts[1:], tokens, side="right")
    ids = slots[tokens, branch] % width
    # All-to-all concatenates messages in source-rank order. Each source already sorted by slot.
    arrival = np.argsort(source * width + ids, kind="stable")
    order = np.argsort(ids[arrival], kind="stable")
    grouped = np.argsort(ids, kind="stable")
    assert np.array_equal(arrival[order], grouped)
    tx = np.bincount(local // width, minlength=ep)
    rx = np.bincount(source, minlength=ep)
    return SimpleNamespace(
        tx=tx.tolist(),
        rx=rx.tolist(),
        sizes=tx,
        ids=score // k,
        score=score,
        order=order,
        offsets=np.bincount(ids, minlength=width).cumsum().astype(np.int32),
        ref=tokens[grouped],
        ref_branch=branch[grouped],
    )


def materialize(q):
    import torch

    for key, value in vars(q).items():
        if isinstance(value, np.ndarray):
            setattr(q, key, torch.as_tensor(value, device="cuda"))
    return q
