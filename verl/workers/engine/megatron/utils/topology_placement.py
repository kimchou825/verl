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

"""Two-host placement using recent R3 source counts and the current primary owners."""

import numpy as np

# EP16 H20 calibration: expert GEMM slope (experiment 36), aggregate routing
# bandwidth (37) and primary migration bandwidth (35). Times are in seconds.
_GEMM_PER_ROW = 0.215e-6
_ROUTE_BPS = 100 * 1024**3
_MOVE_BPS = 48 * 1024**3


def _traffic_costs(layout, source, previous, expert_elements, row_bytes, horizon):
    """Evaluate the exact per-slot quota rule on the estimated source histogram."""
    layers, ranks, width = layout.shape
    n = source.shape[2]
    half = ranks // 2
    layer_index = np.arange(layers)[:, None]
    e = np.arange(n)
    rank = np.arange(ranks)
    primary = layout[:, :, :-1].reshape(layers, n)
    home = np.argsort(primary, axis=1) // (width - 1)
    mask = np.zeros_like(source, dtype=bool)
    mask[layer_index[:, :, None], rank[None, :, None], layout] = True
    count = mask.sum(1)
    # destinations() uses the local copy if available, otherwise the source
    # rank modulo the ordered list of copies. Singletons need no routing loop.
    demand = source.sum(1)
    assigned = np.zeros_like(source)
    assigned[layer_index, home, e] = demand
    layer, expert = np.nonzero(count > 1)
    copies = mask[layer, :, expert]
    owners = np.argsort(~copies, axis=1, kind="stable")
    selected = np.take_along_axis(owners, rank % count[layer, expert, None], axis=1)
    target = np.where(copies, rank, selected)
    assigned[layer, home[layer, expert], expert] = 0
    np.add.at(assigned, (layer[:, None], target, expert[:, None]), source[layer, :, expert])
    peak = assigned.sum(2).max(1)
    # Once opposite-direction rows have been matched, only the host imbalance travels.
    remote = np.abs(source[:, :half].sum(1) - assigned[:, :half].sum(1)).sum(1)
    replica_owners = home[layer_index, layout[:, :, -1]]
    remote_copies = (replica_owners // half != rank // half).sum(1)
    old_home = np.argsort(previous.reshape(layers, n), axis=1) // (width - 1)
    moved = (old_home != home).sum(1)
    cross = (old_home // half != home // half).sum(1)
    # Amortize BF16 weights, FP32 masters and both Adam moments over the window.
    # Intra-host transfers pay only the local cost, modeled at 8x network bandwidth.
    relocation = (cross + (moved - cross) / 8) * 14 * expert_elements / (_MOVE_BPS * horizon)
    refresh = remote_copies * 6 * expert_elements / _ROUTE_BPS
    return peak, peak * _GEMM_PER_ROW + remote * row_bytes / _ROUTE_BPS + refresh + relocation


def _swap_replicas(layout, source, expert_elements, row_bytes):
    """Search disjoint cross-host swaps in parallel for all layers, without moving primaries."""
    out = layout.copy()
    layers, ranks, width = out.shape
    half = ranks // 2
    n = source.shape[2]
    layer_index = np.arange(layers)[:, None]
    home = np.argsort(out[:, :, :-1].reshape(layers, n), axis=1) // (width - 1)
    first = np.zeros((layers, n), dtype=np.int64)
    second = np.zeros_like(first)
    np.add.at(first, (layer_index, out[:, :half].reshape(layers, -1)), 1)
    np.add.at(second, (layer_index, out[:, half:].reshape(layers, -1)), 1)
    # Approximate the marginal change by evenly dividing each expert's rows.
    # The final choice is rescored using actual rank-to-slot routing.
    per_copy = source.sum(1) / (first + second)
    load = per_copy[layer_index[:, :, None], out].sum(2)
    error = first * per_copy - source[:, :half].sum(1)
    a, b = np.indices((half, half)).reshape(2, -1)
    b = b + half
    available = np.ones((layers, ranks), dtype=bool)
    for _ in range(half):
        left = out[:, a, -1]
        right = out[:, b, -1]
        ok = (
            available[:, a]
            & available[:, b]
            & (left != right)
            & (home[layer_index, left] != b)
            & (home[layer_index, right] != a)
        )
        x = per_copy[layer_index, left]
        y = per_copy[layer_index, right]
        gap_a = error[layer_index, left]
        gap_b = error[layer_index, right]
        saved = np.abs(gap_a) + np.abs(gap_b) - np.abs(gap_a - x) - np.abs(gap_b + y)
        copies_delta = 2 * (
            (home[layer_index, left] < half).astype(int) + (home[layer_index, right] >= half).astype(int) - 1
        )
        current = load.max(1, keepdims=True)
        peak = np.maximum(load[:, a] - x + y, load[:, b] - y + x)
        gain = (saved * row_bytes - copies_delta * 6 * expert_elements) / _ROUTE_BPS - np.maximum(
            peak - current, 0
        ) * _GEMM_PER_ROW
        ok &= peak <= np.maximum(current, 1.05 * load.mean(1, keepdims=True))
        gain[~ok] = -np.inf
        best = gain.argmax(1)
        i = np.flatnonzero(gain[np.arange(layers), best] > 0)
        if not len(i):
            break
        j = best[i]
        u, v = a[j], b[j]
        out[i, u, -1], out[i, v, -1] = right[i, j], left[i, j]
        load[i, u] += y[i, j] - x[i, j]
        load[i, v] += x[i, j] - y[i, j]
        error[i, left[i, j]] -= x[i, j]
        error[i, right[i, j]] += y[i, j]
        available[i, u] = False
        available[i, v] = False
    return out


def place_by_host(source, candidate, previous, expert_elements, row_bytes, horizon):
    """Choose the lowest estimated step cost among feasible layouts, layer by layer."""
    layers, ranks, width = candidate.shape
    original = (
        previous[:, :, :-1]
        if previous is not None
        else np.broadcast_to(np.arange(source.shape[2]).reshape(ranks, width - 1), (layers, ranks, width - 1))
    )
    layouts = [candidate]
    if previous is not None:
        layouts.append(previous)
    layouts += [_swap_replicas(x, source, expert_elements, row_bytes) for x in layouts]
    limit = 1.12 * source.sum((1, 2)) / ranks
    best = candidate.copy()
    for i, layout in enumerate(layouts):
        peak, cost = _traffic_costs(layout, source, original, expert_elements, row_bytes, horizon)
        if i == 0:
            best_cost = cost
            # Never make an already imbalanced layer worse. Bound the increase
            # over the HCC candidate even when the global ceiling is loose.
            cap = np.maximum(peak, np.minimum(peak * 1.02, limit))
        else:
            take = (peak <= cap) & (cost < best_cost)
            best[take] = layout[take]
            best_cost[take] = cost[take]
    return best


def _copy_rows(copies, sources):
    """Apply the local-first, rank-modulo fallback to one logical expert per candidate."""
    ranks = np.arange(copies.shape[-1])
    owners = np.argsort(~copies, axis=-1, kind="stable")
    pos = ranks % copies.sum(axis=-1, keepdims=True)
    dest = np.where(copies, ranks, np.take_along_axis(owners, pos, axis=-1))
    rows = np.zeros_like(sources)
    layer, slot = np.ogrid[: copies.shape[0], : copies.shape[1]]
    np.add.at(rows, (layer[:, :, None], slot[:, :, None], dest), sources)
    return rows


def select_replica_count(full, source, expert_elements, row_bytes):
    """Prune a replica only when lower maintenance outweighs load and routing costs."""
    layers, ranks, width = full.shape
    half = ranks // 2
    expert = full[:, :, -1]
    row = np.arange(layers)[:, None]
    rank = np.arange(ranks)
    primary = full[:, :, :-1]
    primary_rank = np.argsort(primary.reshape(layers, -1), axis=1) // (width - 1)
    remote = primary_rank[row, expert] // half != rank // half
    maintenance = 6 * expert_elements * np.where(remote, 1.0, 1.0 / 8) / _ROUTE_BPS
    all_copies = np.zeros_like(source, dtype=bool)
    all_copies[row[:, :, None], rank[None, :, None], full] = True
    weights = source.sum(1)
    load = np.take_along_axis(weights, primary.reshape(layers, -1), axis=1).reshape(layers, ranks, -1).sum(2)
    sources = source[row, :, expert]
    # Replace each replicated primary's total by its actual shares. Repeated
    # replica IDs are counted once when accumulating each rank's initial load.
    copies = all_copies[row, :, expert]
    shares = _copy_rows(copies, sources)
    unique = ~((expert[:, :, None] == expert[:, None, :]) & (rank[:, None] > rank[None, :])).any(2)
    owners = primary_rank[row, expert]
    load += (shares * unique[:, :, None]).sum(1)
    np.add.at(load, (row, owners), -weights[row, expert] * unique)
    ceiling = np.maximum(load.max(1), 1.12 * load.mean(1))
    selected = full.copy()
    for _ in range(ranks):
        active = selected[:, :, -1] >= 0
        without = copies.copy()
        without[:, rank, rank] = False
        alternative = _copy_rows(without, sources)
        new_load = load[:, None, :] + (alternative - shares)
        peaks = new_load.max(2)
        local = sources[:, :, :half].sum(2)
        extra = np.abs(local - alternative[:, :, :half].sum(2)) - np.abs(local - shares[:, :, :half].sum(2))
        cost = (peaks - load.max(1, keepdims=True)) * _GEMM_PER_ROW + extra * row_bytes / _ROUTE_BPS - maintenance
        cost[(~active) | (peaks > ceiling[:, None])] = np.inf
        choice = cost.argmin(1)
        i = np.flatnonzero(cost[np.arange(layers), choice] < 0)
        if i.size == 0:
            break
        j = choice[i]
        selected[i, j, -1] = -1
        load[i] = new_load[i, j]
        same = expert[i] == expert[i, j, None]
        a, b = np.nonzero(same)
        copies[i[a], b, j[a]] = False
        shares[i[a], b] = alternative[i[a], j[a]]
    return selected
