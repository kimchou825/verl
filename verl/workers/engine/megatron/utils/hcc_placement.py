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

"""HCC placement from MindSpeed-RL c1286b63, verl_examples/configs/expert_placement.py."""

import logging
import random
from collections import defaultdict


class ExpertPlacementOptimizer:
    def __init__(self, num_experts, num_nodes, layer_id, replica_expert=0):
        self.num_experts = num_experts
        self.num_nodes = num_nodes
        self.npus_per_node = 8
        self.layer_id = layer_id
        self.replica_expert = replica_expert  # 新增参数：需要添加的冗余专家数量
        self.token_expert = {}  # token_id -> set of expert_ids
        self.expert_node = {}
        avg_num_experts = num_experts // num_nodes
        for i in range(num_nodes):
            mapping = [j for j in range(i * avg_num_experts, (i + 1) * avg_num_experts)]
            self.expert_node[i] = mapping
        self.expert_load = defaultdict(int)  # expert_id -> load
        self.original_num_experts = num_experts  # 保存原始专家数量
        self.replica_counts = {expert_id: 1 for expert_id in range(self.original_num_experts)}

    def get_expert_load(self, json_data: dict):
        """从新的JSON格式中获取专家负载"""
        if not json_data:
            return

        for expert_id_str, load in json_data.items():
            try:
                expert_id = int(expert_id_str)
                if 0 <= expert_id < self.num_experts:
                    self.expert_load[expert_id] += load
            except ValueError:
                logging.warning(f"无效的专家ID: {expert_id_str}")

        for expert_id in range(self.num_experts):
            if expert_id not in self.expert_load:
                self.expert_load[expert_id] = 0

    def add_replica_experts(self):
        if self.replica_expert <= 0:
            return

        current_expert_load = self.expert_load.copy()

        replica_counts = self.replica_counts  # 初始每个专家有1个副本（自己）

        eligible = list(current_expert_load)
        for _ in range(self.replica_expert):
            max_expert = max(eligible, key=current_expert_load.get)

            replica_counts[max_expert] += 1

            total_replicas = replica_counts[max_expert]
            # Split the original load once, including the primary in the divisor.
            current_expert_load[max_expert] = self.expert_load[max_expert] // total_replicas
            if total_replicas == self.npus_per_node:
                eligible.remove(max_expert)

        self.expert_load = current_expert_load

        self.replica_counts = replica_counts  # 存储每个专家的副本数量

    def solve_with_coactivation_constraint(self, previous=None):
        self.add_replica_experts()

        expert_load, group_num = self.get_expert_load_and_group_capacity()
        groups = self.greedy_grouping_with_replicas(expert_load, group_num, self.replica_counts, previous)

        return groups

    def get_expert_load_and_group_capacity(self):
        """
        统计每个专家的token负载，计算平均节点负载和group容量。
        """
        num_experts = self.num_experts
        expert_load = self.expert_load
        for e in range(num_experts):
            expert_load.setdefault(e, 0)
        group_num = self.num_nodes * self.npus_per_node  # 每个group最多8个专家
        return expert_load, group_num

    def greedy_grouping_with_replicas(self, expert_load, group_num, replica_counts, previous=None):
        """
        严格实现：
          - 每个 group 的副本专家数量一致（强约束）
          - 每个 group 的原始专家数量一致（强约束）
          - 同一专家的副本全部在同一个 unit（unit = self.npus_per_node groups），且原始不在同 group
          - 同 unit 内对非冗余原始专家做负载微调
        若数学可行性不满足，会抛出异常并给出提示。
        返回：groups 列表，len==group_num，每项为 {"original": [...], "replica": [...]}
        """

        group_num = int(group_num)
        unit_size = int(self.npus_per_node)
        if group_num % unit_size != 0:
            raise ValueError(f"group_num ({group_num}) must be divisible by npus_per_node ({unit_size}).")
        unit_count = group_num // unit_size

        replica_counts = {int(k): int(v) for k, v in replica_counts.items()}

        num_experts = len(replica_counts)

        total_replicas = sum((c - 1) for c in replica_counts.values() if c > 1)

        if num_experts % group_num != 0:
            raise ValueError(
                f"无法保证每个 group 的原始专家数量相等：num_experts={num_experts} 不能整除 group_num={group_num}。"
            )
        if total_replicas % group_num != 0:
            raise ValueError(f"副本数不均：total_replicas={total_replicas} 不能整除 group_num={group_num}。")

        orig_per_group = num_experts // group_num
        replica_per_group = total_replicas // group_num
        target_size = orig_per_group + replica_per_group  # 每 group 总实例数

        groups = [{"original": [], "replica": []} for _ in range(group_num)]
        units = [list(range(u * unit_size, (u + 1) * unit_size)) for u in range(unit_count)]

        def group_replica_count(gid):
            return len(groups[gid]["replica"])

        def group_original_count(gid):
            return len(groups[gid]["original"])

        def group_load(gid):
            return sum(expert_load.get(e, 0) for e in groups[gid]["original"]) + sum(
                expert_load.get(e, 0) for e in groups[gid]["replica"]
            )

        multi_list = sorted(
            [(eid, replica_counts[eid] - 1) for eid in replica_counts if replica_counts[eid] > 1],
            key=lambda x: (x[1], expert_load.get(x[0], 0)),
            reverse=True,
        )

        for eid, rcount in multi_list:
            if rcount <= 0:
                continue
            if rcount > unit_size - 1:
                raise ValueError(
                    f"专家 {eid} 的副本数 {rcount} 超过单 unit 中可放的不同 group 数 (unit_size-1={unit_size - 1})。"
                )

            placed = False
            unit_order = list(range(unit_count))
            random.shuffle(unit_order)
            for u in unit_order:
                candidate_gids = sorted(
                    units[u], key=lambda g: (group_replica_count(g), len(groups[g]["replica"]), group_load(g))
                )
                slots = []
                for gid in candidate_gids:
                    if (
                        group_replica_count(gid) < replica_per_group
                        and len(groups[gid]["replica"]) < replica_per_group
                        and len(groups[gid]["original"]) + len(groups[gid]["replica"]) < target_size
                    ):
                        if eid in groups[gid]["replica"]:
                            continue
                        slots.append(gid)
                        if len(slots) == rcount:
                            break
                if len(slots) == rcount:
                    for gid in slots:
                        groups[gid]["replica"].append(eid)
                    placed = True
                    break
            if not placed:
                raise RuntimeError(
                    f"无法在任何单个 unit 中为专家 {eid} 放下 {rcount} 个副本。请减少副本或增加 unit 容量。"
                )

        for eid, cnt in replica_counts.items():
            cnt = int(cnt)
            if cnt > 1:
                found_unit = None
                for u in range(unit_count):
                    if any(eid in groups[gid]["replica"] for gid in units[u]):
                        found_unit = u
                        break
                if found_unit is None:
                    raise RuntimeError(f"专家 {eid} 在阶段1没有副本放置记录，但 cnt>1。")
                candidate = [
                    gid
                    for gid in units[found_unit]
                    if eid not in groups[gid]["replica"]
                    and eid not in groups[gid]["original"]
                    and group_original_count(gid) < orig_per_group
                    and (len(groups[gid]["original"]) + len(groups[gid]["replica"])) < target_size
                ]
                candidate.sort(key=lambda g: (group_original_count(g), group_load(g)))
                if candidate:
                    groups[candidate[0]]["original"].append(eid)
                else:
                    placed = False
                    for gid in range(group_num):
                        if (
                            eid not in groups[gid]["replica"]
                            and group_original_count(gid) < orig_per_group
                            and (len(groups[gid]["original"]) + len(groups[gid]["replica"])) < target_size
                        ):
                            groups[gid]["original"].append(eid)
                            logging.warning(
                                f"[Layer {self.layer_id}] 原始专家 {eid} 从 unit {found_unit} 改放到 group {gid}"
                            )
                            placed = True
                            break
                    if not placed:
                        raise RuntimeError(f"无法为专家 {eid} 放置原始实例（无 original 槽可用）。")

        single_experts = [eid for eid, c in replica_counts.items() if int(c) == 1]
        if previous is not None:
            # The new replicated experts already occupy their slots. Keep the
            # other primaries on their owners, then balance displaced experts.
            kept = set()
            for gid, row in enumerate(previous):
                room = orig_per_group - group_original_count(gid)
                local = [eid for eid in row if replica_counts[eid] == 1]
                if len(local) > room:
                    local.sort(key=expert_load.get)
                retained = local[:room]
                groups[gid]["original"].extend(retained)
                kept.update(retained)
            single_experts = [eid for eid in single_experts if eid not in kept]
        orig_slots = []
        for gid in range(group_num):
            rem = orig_per_group - group_original_count(gid)
            for _ in range(rem):
                orig_slots.append(gid)
        single_experts.sort(key=lambda e: expert_load.get(e, 0), reverse=True)
        for e in single_experts:
            if not orig_slots:
                raise RuntimeError("原始槽位不足，分配出错。")
            best_gid = min(orig_slots, key=lambda g: group_load(g))
            groups[best_gid]["original"].append(e)
            orig_slots.remove(best_gid)

        for gid in range(group_num):
            if group_original_count(gid) != orig_per_group:
                raise RuntimeError(f"group {gid} 原始数量不一致: {group_original_count(gid)} != {orig_per_group}")
            if group_replica_count(gid) != replica_per_group:
                raise RuntimeError(f"group {gid} 副本数量不一致: {group_replica_count(gid)} != {replica_per_group}")
            if (group_original_count(gid) + group_replica_count(gid)) != target_size:
                raise RuntimeError(
                    f"group {gid} 槽位数: {group_original_count(gid) + group_replica_count(gid)} != {target_size}"
                )

        redundant_experts = {eid for eid, c in replica_counts.items() if int(c) > 1}
        for u in range(unit_count):
            unit_gids = units[u]
            improved = True
            iter_limit = 1000
            while improved and iter_limit > 0:
                iter_limit -= 1
                improved = False
                max_gid = max(unit_gids, key=group_load)
                min_gid = min(unit_gids, key=group_load)
                load_diff = group_load(max_gid) - group_load(min_gid)
                if load_diff <= 0:
                    break
                best_gain = 0.0
                best_pair = None
                for e1 in list(groups[max_gid]["original"]):
                    if e1 in redundant_experts:
                        continue
                    for e2 in list(groups[min_gid]["original"]):
                        if e2 in redundant_experts:
                            continue
                        new_max = group_load(max_gid) - expert_load.get(e1, 0) + expert_load.get(e2, 0)
                        new_min = group_load(min_gid) - expert_load.get(e2, 0) + expert_load.get(e1, 0)
                        new_diff = abs(new_max - new_min)
                        gain = load_diff - new_diff
                        if gain > best_gain + 1e-12:
                            best_gain = gain
                            best_pair = (e1, e2)
                if best_pair:
                    e1, e2 = best_pair
                    groups[max_gid]["original"].remove(e1)
                    groups[min_gid]["original"].remove(e2)
                    groups[max_gid]["original"].append(e2)
                    groups[min_gid]["original"].append(e1)
                    improved = True
        if previous is not None:
            # Unmoved parameters keep their physical slots and optimizer views.
            for row, group in zip(previous, groups, strict=True):
                prior = set(row)
                current = set(group["original"])
                incoming = iter(e for e in group["original"] if e not in prior)
                group["original"] = [e if e in current else next(incoming) for e in row]
        final_groups = [group["original"] + group["replica"] for group in groups]

        return final_groups
