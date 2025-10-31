#include "../src/matrix_ops.hpp"
#include "../src/tensor.hpp"
#include "../src/cpu_info.hpp"
#include "../src/adaptive_config.hpp"
#include <chrono>
#include <iostream>
#include <vector>
#include <sched.h>

int main() {
    // CPU pinning to dedicate cores 0-3 for isolation
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int i = 0; i < 4; ++i) {
        CPU_SET(i, &cpuset);
    }
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);

    CPUInfo cpu = get_cpu_info();
    AdaptiveConfig config = get_adaptive_config(cpu);

    std::vector<size_t> sizes = {500, 1000, 1500};

    for (size_t n : sizes) {
        Tensor A({n, n});
        Tensor B({n, n});
        Tensor C({n, n});

        std::fill(A.data(), A.data() + A.size(), 1.0f);
        std::fill(B.data(), B.data() + B.size(), 1.0f);

        auto start = std::chrono::high_resolution_clock::now();
        gemm(A, B, C, config);
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> diff = end - start;
        std::cout << "GKCC GEMM time for " << n << "x" << n << " (adaptive): " << diff.count() << " s" << std::endl;
    }

    return 0;
}