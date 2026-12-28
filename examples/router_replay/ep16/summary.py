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

"""Aggregate forward/reverse passes over saved batches using the slowest rank."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def save(file, rows):
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


root = Path(sys.argv[1])
runs = defaultdict(list)
for rank in range(16):
    for line in (root / f"rank-{rank}.jsonl").read_text().splitlines():
        r = json.loads(line)
        model, index = r["model"].rsplit("_", 1)
        assert r["rank"] == rank
        runs[model, int(index), r["trial"], r["arm"]].append(r)
steps = []
numbers = []
for (model, idx, t, arm), values in runs.items():
    assert sorted(x["rank"] for x in values) == list(range(16))
    sample = values[0]
    if not t:
        row = dict(
            model=model, batch=idx, arm=arm, checked_primary_tensors=sum(x.get("grad_tensors_exact", 0) for x in values)
        )
        if idx == 4 and arm == "hcc":
            assert row["checked_primary_tensors"] > 0
        for key in ["output", "dx", "dp"]:
            a, b = map(sum, zip(*(x[key] for x in values), strict=True))
            assert b > 0
            row[key] = math.sqrt(a / b)
        numbers.append(row)
    else:
        steps.append(
            dict(
                model=model,
                batch=idx,
                trial=t,
                arm=arm,
                positions=sample["positions"],
                ratio=sample["ratio"],
                seconds=max(x["seconds"] for x in values),
                peak_gib=max(x["peak"] for x in values),
                **{
                    k: mean(x.get(k, 0) for x in values)
                    for k in [
                        "refresh",
                        "fb",
                        "merge",
                        "refresh_active",
                        "merge_active",
                        "refresh_bytes",
                        "merge_bytes",
                    ]
                },
            )
        )
result = []
for name in sorted({x[0] for x in runs}):
    for trial in [1, 2, 0]:
        data = {}
        for arm in ("base", "placed", "hcc"):
            rows = [s for s in steps if (not trial or s["trial"] == trial) and s["arm"] == arm and s["model"] == name]
            assert len(rows) == (12 if trial else 24) and {x["batch"] for x in rows} == set(range(1, 13))
            tokens = sum(s["positions"] for s in rows)
            total = sum(s["seconds"] for s in rows)
            data[arm] = dict(
                model=name,
                order=trial,
                arm=arm,
                positions=tokens,
                seconds=total,
                tps=tokens / total,
                peak_gib=max(s["peak_gib"] for s in rows),
                ratio=sum(s["ratio"] * s["positions"] for s in rows) / tokens,
                **{k: mean(x[k] for x in rows) for k in ["refresh", "fb", "merge", "refresh_active", "merge_active"]},
            )
        for arm, r in data.items():
            for ref in ["base", "placed"]:
                assert r["positions"] == data[ref]["positions"]
                r["vs_" + ref] = 100 * (r["tps"] / data[ref]["tps"] - 1)
            result.append(r)
            if not trial:
                print(name, arm, *[round(r[k], 3) for k in ["tps", "peak_gib", "ratio", "vs_base", "vs_placed"]])
save(root / "steps.csv", steps)
save(root / "numeric.csv", numbers)
save(root / "summary.csv", result)
