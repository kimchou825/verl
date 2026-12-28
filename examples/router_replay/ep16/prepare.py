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

"""Materialize all twelve batches using the original saved placements."""

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from placement import refill_slots

from verl.workers.engine.megatron.utils.resident_experts import static_placement


def boundaries(prompt, decode):
    splits = [0]
    for lengths in (prompt + decode).reshape(8, 32):
        padded = lengths + lengths % 2
        start = np.cumsum(padded) - padded
        left = int(np.clip(padded.sum() // 2 - start, 0, lengths - 1).sum())
        splits.extend([splits[-1] + left, splits[-1] + int((lengths - 1).sum())])
    return np.array(splits, dtype=np.int64)


if len(sys.argv) < 5:
    raise SystemExit("Usage: prepare.py METADATA ARCHIVES OUTPUT MODEL [MODEL ...]")
base, archives, output = map(Path, sys.argv[1:4])
output.mkdir(exist_ok=True, parents=True)
for model in sys.argv[4:]:
    src = base / "results" / model
    cfg = json.loads((src / "model.json").read_text())
    experts = cfg["experts"]
    ids = {}
    with tarfile.open(archives / (model + ".tar.gz")) as t:
        for item in t:
            if not item.name.endswith(".npz"):
                continue
            step = int(Path(item.name).stem)
            with np.load(io.BytesIO(t.extractfile(item).read())) as d:
                native = d["routes"]
                offsets = boundaries(d["prompt"], d["decode"])
            assert native.shape[0] == offsets[-1]
            if step == 1:
                counts = np.stack([np.bincount(x.ravel(), minlength=experts) for x in native.transpose(1, 0, 2)])
                placed = static_placement(counts, 16)
            layout = np.array(json.loads((src / ("layout-01.json" if step < 10 else "layout-10.json")).read_text()))
            hcc = refill_slots(native, offsets, layout, experts)
            assert all(np.array_equal(y.ravel()[hcc[:, idx]], native[:, idx]) for idx, y in enumerate(layout))
            key = f"{model}_{step:02}"
            ids[step] = len(native)
            np.savez_compressed(
                output / (key + ".npz"),
                sizes=np.diff(offsets),
                native=native.transpose(1, 0, 2),
                refill=hcc.transpose(1, 0, 2),
                hidden=cfg["hidden"],
                intermediate=cfg["intermediate"],
                experts=experts,
                placed=placed,
                hcc=layout,
            )
    assert sorted(ids) == list(range(1, 13))
    print(model, sum(ids.values()), flush=True)
