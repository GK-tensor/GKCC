#include "../src/matrix_ops.hpp"
#include "../src/tensor.hpp"
#include "../src/cpu_info.hpp"
#include "../src/adaptive_config.hpp"
#include <chrono>
#include <iostream>
#include <functional>
#include <sched.h>

float relu(float x) { return x > 0 ? x : 0; }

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

    size_t n = 500;
    Tensor A({n, n});
    Tensor B({n, n});
    Tensor C1({n, n});
    Tensor C2({n, n});
    Tensor bias({1, n});

    std::fill(A.data(), A.data() + A.size(), 1.0f);
    std::fill(B.data(), B.data() + B.size(), 1.0f);
    std::fill(bias.data(), bias.data() + bias.size(), 0.1f);

    // Benchmark separate GEMM + bias + activation
    auto start1 = std::chrono::high_resolution_clock::now();
    gemm_bias(A, B, C1, bias, config);
    for (size_t i = 0; i < C1.size(); ++i) {
        C1.data()[i] = relu(C1.data()[i]);
    }
    auto end1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff1 = end1 - start1;
    std::cout << "Separate GEMM + bias + ReLU time: " << diff1.count() << " s" << std::endl;

    // Benchmark fused
    auto start2 = std::chrono::high_resolution_clock::now();
    gemm_bias_activation(A, B, C2, bias, relu, config);
    auto end2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff2 = end2 - start2;
    std::cout << "Fused GEMM + bias + ReLU time: " << diff2.count() << " s" << std::endl;

    return 0;
}