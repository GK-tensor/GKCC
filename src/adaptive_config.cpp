#include "adaptive_config.hpp"

AdaptiveConfig get_adaptive_config(const CPUInfo& info) {
    AdaptiveConfig config;

    // Detect CPU microarchitecture (simple: assume Intel Skylake if AVX512)
    config.is_intel_skylake = info.has_avx512;

    // Adjust block size based on L1 cache and microarch
    size_t base_block = info.l1_cache_size_kb * 1024 / (3 * sizeof(float) * 4);
    config.block_size = config.is_intel_skylake ? base_block * 2 : base_block; // Larger for Skylake

    // Prefetch distance based on cache hierarchy and microarch
    config.prefetch_distance = config.is_intel_skylake ? info.l2_cache_size_kb / 32 : info.l2_cache_size_kb / 64; // Shorter for Skylake

    config.use_simd = info.has_avx;
    config.use_avx512 = info.has_avx512;

    return config;
}