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
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("pack", &pack, pybind11::call_guard<pybind11::gil_scoped_release>());
}
