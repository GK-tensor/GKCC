#ifndef CPU_INFO_HPP
#define CPU_INFO_HPP

#include <cstdint>

struct CPUInfo {
    uint32_t l1_cache_size_kb;
    uint32_t l2_cache_size_kb;
    uint32_t l3_cache_size_kb;
    bool has_avx;
    bool has_avx512;
    uint32_t core_count;
};

CPUInfo get_cpu_info();

#endif