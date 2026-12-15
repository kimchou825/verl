// Copyright 2026 Individual Contributor: kimchou825
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/Parallel.h>
#include <ATen/ops/empty.h>
#include <c10/util/BFloat16.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace {
struct Candidate {
    int32_t index;
    float weight, avg, avg_sq;
};

// Each tile owns its output, so the second pass only touches selected entries.
constexpr int64_t tile_size = 32768;

// Adjacent FP32 values differ by one bit-pattern step. Negative values run
// in the opposite direction. At either signed zero, step toward the target.
inline float outward(float x, bool upward) {
    const auto bits = std::bit_cast<uint32_t>(x);
    const auto magnitude = bits & 0x7fffffffU;
    const auto next = (bits >> 31) == upward ? bits - 1 : bits + 1;
    const auto zero_step = upward ? 1U : 0x80000001U;
    const auto target = upward ? 0x7f800000U : 0xff800000U;
    const auto adjacent = bits == target ? bits : next;
    return std::bit_cast<float>(magnitude == 0 ? zero_step : adjacent);
}

auto pack(const at::Tensor& weight, const std::optional<at::Tensor>& avg,
          const std::optional<at::Tensor>& avg_sq, double beta1, double beta2,
          double eps_sq, double grad_term, double scale, float decay) {
    const auto n = weight.numel();
    auto data = [n](const at::Tensor& t) {
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && t.numel() == n,
                    "Expected contiguous CPU shards of the same length");
        return t.const_data_ptr<float>();
    };
    const auto* w = data(weight);
    const auto* m = avg ? data(*avg) : nullptr;
    const auto* v = avg_sq ? data(*avg_sq) : nullptr;
    const auto tiles = (n + tile_size - 1) / tile_size;
    std::vector<std::vector<Candidate>> selected(tiles);
    constexpr double padding = 1.0 + 32 * std::numeric_limits<float>::epsilon();

    at::parallel_for(0, tiles, 1, [&](int64_t first, int64_t last) {
        for (auto t = first; t < last; ++t) {
            auto& out = selected[t];
            const auto end = std::min(n, (t + 1) * tile_size);
            out.reserve((end - t * tile_size) / 16);
            // Keep the mask and source rows in L1 while separating SIMD
            // arithmetic from the variable-length candidate writes.
            constexpr int64_t lanes = 256;
            alignas(64) int32_t mask[lanes];
            for (auto base = t * tile_size; base < end; base += lanes) {
                const auto count = std::min(lanes, end - base);
                static constexpr float zeros[lanes] = {};
                const auto* means = m ? m + base : zeros;
                const auto* squares = v ? v + base : zeros;
                #pragma omp simd
                for (int64_t j = 0; j < count; ++j) {
                    const auto i = base + j;
                    const double p = beta1 * means[j];
                    const double history = (p * p) / (beta2 * squares[j] + eps_sq);
                    const double radius = scale * std::sqrt(history + grad_term) * padding;
                    const float center = w[i] * decay;
                    const auto lo = c10::BFloat16(outward(static_cast<float>(center - radius), false)).x;
                    const auto hi = c10::BFloat16(outward(static_cast<float>(center + radius), true)).x;
                    const auto original = c10::BFloat16(w[i]).x;
                    mask[j] = (lo ^ original) | (hi ^ original);
                }
                for (int64_t j = 0; j < count; ++j) {
                    if (mask[j]) {
                        const auto i = base + j;
                        out.push_back({static_cast<int32_t>(i), w[i], means[j], squares[j]});
                    }
                }
            }
        }
    });

    std::vector<int64_t> offsets(tiles + 1);
    for (int64_t t = 0; t < tiles; ++t) {
        offsets[t + 1] = offsets[t] + selected[t].size();
    }
    const auto size = offsets.back();
    auto indices = at::empty({size}, at::kInt);
    auto weights = at::empty({size}, at::kFloat);
    auto means = at::empty({size}, at::kFloat);
    auto squares = at::empty({size}, at::kFloat);
    auto* idx = indices.data_ptr<int32_t>();
    auto* dst_w = weights.data_ptr<float>();
    auto* dst_m = means.data_ptr<float>();
    auto* dst_v = squares.data_ptr<float>();
    at::parallel_for(0, tiles, 1, [&](int64_t first, int64_t last) {
        for (auto t = first; t < last; ++t) {
            auto pos = offsets[t];
            for (const auto& entry : selected[t]) {
                idx[pos] = entry.index;
                dst_w[pos] = entry.weight;
                dst_m[pos] = entry.avg;
                dst_v[pos] = entry.avg_sq;
                ++pos;
            }
        }
    });
    return std::make_tuple(indices, weights, means, squares);
}

// A change is one shard-local int32 position and the new BF16 bits.
// Use three consecutive 16-bit words so records have no alignment padding.
at::Tensor publish(at::Tensor policy, const at::Tensor& indices,
                   const at::Tensor& values, int64_t offset) {
    const auto n = indices.numel();
    TORCH_CHECK(policy.is_cpu() && policy.is_contiguous() && indices.is_cpu() &&
                indices.is_contiguous() && values.is_cpu() && values.is_contiguous() &&
                values.numel() == n && offset >= 0 &&
                policy.numel() <= std::numeric_limits<int32_t>::max());
    auto* dst = policy.data_ptr<c10::BFloat16>();
    const auto* idx = indices.const_data_ptr<int32_t>();
    const auto* src = values.const_data_ptr<c10::BFloat16>();
    auto packed = at::empty({n, 3}, at::kShort);
    auto* out = packed.data_ptr<int16_t>();
    const auto tiles = (n + tile_size - 1) / tile_size;
    std::vector<int64_t> counts(tiles);
    at::parallel_for(0, tiles, 1, [&](int64_t first, int64_t last) {
        for (auto t = first; t < last; ++t) {
            const auto begin = t * tile_size;
            const auto end = std::min(n, begin + tile_size);
            auto pos = begin;
            for (auto i = begin; i < end; ++i) {
                const auto j = offset + idx[i];
                if (dst[j].x != src[i].x) {
                    dst[j] = src[i];
                    out[3 * pos] = static_cast<int16_t>(j);
                    out[3 * pos + 1] = static_cast<int16_t>(j >> 16);
                    out[3 * pos + 2] = std::bit_cast<int16_t>(src[i].x);
                    ++pos;
                }
            }
            counts[t] = pos - begin;
        }
    });
    int64_t size = 0;
    for (int64_t t = 0; t < tiles; ++t) {
        if (counts[t] && size != t * tile_size) {
            std::memmove(out + 3 * size, out + 3 * t * tile_size, 6 * counts[t]);
        }
        size += counts[t];
    }
    return packed.narrow(0, 0, size);
}

void apply_peer(at::Tensor policy, const at::Tensor& packed) {
    TORCH_CHECK(policy.is_cpu() && policy.is_contiguous() && packed.is_cpu() &&
                packed.is_contiguous() && packed.dim() == 2 && packed.size(1) == 3);
    auto* dst = policy.data_ptr<c10::BFloat16>();
    const auto* in = packed.const_data_ptr<int16_t>();
    at::parallel_for(0, packed.size(0), tile_size, [&](int64_t start, int64_t end) {
        for (auto i = start; i < end; ++i) {
            const auto j = static_cast<uint16_t>(in[3 * i]) |
                           (static_cast<uint32_t>(static_cast<uint16_t>(in[3 * i + 1])) << 16);
            dst[j].x = std::bit_cast<uint16_t>(in[3 * i + 2]);
        }
    });
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("publish", &publish, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("apply_peer", &apply_peer, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("pack", &pack, pybind11::call_guard<pybind11::gil_scoped_release>());
}
