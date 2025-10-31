#include "cpu_info.hpp"
#include <cpuid.h>
#include <thread>

CPUInfo get_cpu_info() {
    CPUInfo info = {0};

    // Core count
    info.core_count = std::thread::hardware_concurrency();

    // CPUID for AVX/AVX512
    unsigned int eax, ebx, ecx, edx;
    __cpuid(1, eax, ebx, ecx, edx);
    info.has_avx = (ecx & (1 << 28)) != 0;

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    info.has_avx512 = (ebx & (1 << 16)) != 0; // AVX512F

    // Cache sizes - simplified, using typical values
    // For production, parse CPUID leaf 4 properly
    info.l1_cache_size_kb = 32;
    info.l2_cache_size_kb = 256;
    info.l3_cache_size_kb = 8192; // 8MB

    return info;
}