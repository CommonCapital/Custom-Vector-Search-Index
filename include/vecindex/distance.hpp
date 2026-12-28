// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>

namespace vecindex::detail {

// Floating-point sums may not be reordered by the compiler, which prevents it from
// using vector instructions. Keeping sixteen separate sums allows that, on any
// processor and without special flags.
inline constexpr std::size_t lanes = 16;

template <typename Term>
float sum_terms(const float* a, const float* b, std::size_t size, Term term) noexcept {
    float sums[lanes] = {};
    std::size_t i = 0;
    for (; i + lanes <= size; i += lanes) {
        for (std::size_t j = 0; j < lanes; ++j) sums[j] += term(a[i + j], b[i + j]);
    }
    float rest = 0;
    for (; i < size; ++i) rest += term(a[i], b[i]);
    for (std::size_t width = lanes / 2; width > 0; width /= 2) {
        for (std::size_t j = 0; j < width; ++j) sums[j] += sums[j + width];
    }
    return sums[0] + rest;
}

inline float dot(const float* a, const float* b, std::size_t size) noexcept {
    return sum_terms(a, b, size, [](float x, float y) { return x * y; });
}

inline float squared_l2(const float* a, const float* b, std::size_t size) noexcept {
    return sum_terms(a, b, size, [](float x, float y) { return (x - y) * (x - y); });
}

inline void prefetch(const void* address) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address);
#else
    (void)address;
#endif
}

}  // namespace vecindex::detail
