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


"""Join one single-host GRPO log by step and print one JSON record per rollout."""

import json
import re
import sys


def overlap(start, end, left, right):
    """Return the intersection of two time intervals in seconds."""
    return max(0.0, min(end, right) - max(start, left))


def summarize(lines):
    """Match sampling at step t with master update t-1 and candidate preparation t."""
    samples, updates, steps = {}, {}, {}
    for line in lines:
        if match := re.search(r"policy_(sample|release) (\{.*\})", line):
            event = json.loads(match[2])
            if match[1] == "sample":
                samples[event["step"]] = event
            else:
                updates[event["update"]] = event
        elif "timing_s/step:" in line:
            values = dict(re.findall(r"(?<![\w/])(step|timing_s/[\w/]+|perf/total_num_tokens):([-+0-9.eE]+)", line))
            step = int(values.pop("step"))
            steps[step] = {key: float(value) for key, value in values.items()}

    if not steps or ((samples or updates) and not (samples.keys() == updates.keys() == steps.keys())):
        raise ValueError("Incomplete step, update or sample logs. Check training completion and skipped updates.")
    for step, timing in sorted(steps.items()):
        row = {"step": step, **timing}
        if step in samples:
            s, update = samples[step], updates[step]
            row.update(update)
            row["responses"] = s["count"]
            row["sample_s"] = s["end"] - s["begin"]
            row["tail_s"] = s["end"] - s["t80"]
            row["optimizer_to_ready_s"] = s["ready"] - update["optimizer_start"]
            if step + 1 in samples:
                row["cycle_s"] = samples[step + 1]["begin"] - s["begin"]
            for name, event in (("master", updates.get(step - 1, {})), ("prepare", update)):
                if f"{name}_start" in event:
                    start, end = event[f"{name}_start"], event[f"{name}_end"]
                    row[f"{name}_during_sample_s"] = overlap(start, end, s["begin"], s["end"])
                    row[f"{name}_during_tail_s"] = overlap(start, end, s["t80"], s["end"])
        yield row


if __name__ == "__main__":
    with open(sys.argv[1]) as log:
        for record in summarize(log):
            print(json.dumps(record))
