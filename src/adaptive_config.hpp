#ifndef ADAPTIVE_CONFIG_HPP
#define ADAPTIVE_CONFIG_HPP

#include "cpu_info.hpp"
#include <cstddef>

struct AdaptiveConfig {
    size_t block_size;
    size_t prefetch_distance;
    bool use_simd;
    bool use_avx512;
    bool is_intel_skylake;
};

AdaptiveConfig get_adaptive_config(const CPUInfo& info);

#endif