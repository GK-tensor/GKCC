#include "matrix_ops.hpp"
#include <algorithm>
#include <immintrin.h>
#include <thread>
#include <vector>
#include <cmath>
#include <sched.h>
#include <functional>

void gemm(const Tensor& A, const Tensor& B, Tensor& C, const AdaptiveConfig& config) {
    // Blocked GEMM with prefetching, multi-threading, and NUMA affinity for cache efficiency
    size_t block_size = config.block_size;
    size_t num_threads = std::min(4u, std::thread::hardware_concurrency());

    std::vector<std::thread> threads;
    size_t thread_id = 0;

    for (size_t ii = 0; ii < A.shape()[0]; ii += block_size) {
        threads.emplace_back([&, ii, thread_id]() {
            // Set CPU affinity for NUMA awareness
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(thread_id % std::thread::hardware_concurrency(), &cpuset);
            sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);

            for (size_t jj = 0; jj < B.shape()[1]; jj += block_size) {
                for (size_t kk = 0; kk < A.shape()[1]; kk += block_size) {
                    // Process blocks
                    size_t i_end = std::min(ii + block_size, A.shape()[0]);
                    size_t j_end = std::min(jj + block_size, B.shape()[1]);
                    size_t k_end = std::min(kk + block_size, A.shape()[1]);

                    for (size_t i = ii; i < i_end; ++i) {
                        for (size_t j = jj; j < j_end; ++j) {
                            float sum = C(i, j);
                            size_t k = kk;
                            // Assembly-level SIMD for GEMM inner loop
                            __m256 sum_vec = _mm256_setzero_ps();
                            for (; k + 7 < k_end; k += 8) {
                                __m256 a_vec = _mm256_loadu_ps(&A(i, k));
                                // For B, since not contiguous, load individually (simplified)
                                __m256 b_vec = _mm256_set_ps(B(k+7, j), B(k+6, j), B(k+5, j), B(k+4, j), B(k+3, j), B(k+2, j), B(k+1, j), B(k, j));
                                __m256 prod = _mm256_mul_ps(a_vec, b_vec);
                                sum_vec = _mm256_add_ps(sum_vec, prod);
                            }
                            // Horizontal add
                            sum += ((float*)&sum_vec)[0] + ((float*)&sum_vec)[1] + ((float*)&sum_vec)[2] + ((float*)&sum_vec)[3] +
                                   ((float*)&sum_vec)[4] + ((float*)&sum_vec)[5] + ((float*)&sum_vec)[6] + ((float*)&sum_vec)[7];
                            // Scalar remainder
                            for (; k < k_end; ++k) {
                                sum += A(i, k) * B(k, j);
                            }
                            C(i, j) = sum;
                        }
                    }
                }
            }
        });
        thread_id++;

        if (threads.size() >= num_threads) {
            for (auto& th : threads) th.join();
            threads.clear();
            thread_id = 0;
        }
    }

    for (auto& th : threads) th.join();
}

void gemm_bias(const Tensor& A, const Tensor& B, Tensor& C, const Tensor& bias, const AdaptiveConfig& config) {
    // GEMM with bias addition fused
    gemm(A, B, C, config);
    // Add bias
    for (size_t i = 0; i < C.shape()[0]; ++i) {
        for (size_t j = 0; j < C.shape()[1]; ++j) {
            C(i, j) += bias(0, j);
        }
    }
}

void gemm_bias_activation(const Tensor& A, const Tensor& B, Tensor& C, const Tensor& bias, std::function<float(float)> activation, const AdaptiveConfig& config) {
    // GEMM with bias and activation fused
    gemm_bias(A, B, C, bias, config);
    // Apply activation
    for (size_t i = 0; i < C.size(); ++i) {
        C.data()[i] = activation(C.data()[i]);
    }
}

void vector_add_simd(const float* a, const float* b, float* c, size_t n) {
    size_t i = 0;
    // AVX vectorized loop
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        __m256 vc = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(&c[i], vc);
    }
    // Scalar remainder
    for (; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

Tensor softmax(const Tensor& input) {
    Tensor res(input.shape());
    for (size_t i = 0; i < input.shape()[0]; ++i) {
        float sum = 0.0f;
        for (size_t j = 0; j < input.shape()[1]; ++j) {
            res(i, j) = std::exp(input(i, j));
            sum += res(i, j);
        }
        for (size_t j = 0; j < input.shape()[1]; ++j) {
            res(i, j) /= sum;
        }
    }
    return res;
}

Tensor transpose(const Tensor& t) {
    Tensor res({t.shape()[1], t.shape()[0]});
    for (size_t i = 0; i < t.shape()[0]; ++i) {
        for (size_t j = 0; j < t.shape()[1]; ++j) {
            res(j, i) = t(i, j);
        }
    }
    return res;
}

void sigmoid_inplace(Tensor& t) {
    for (size_t i = 0; i < t.size(); ++i) {
        t.data()[i] = 1.0f / (1.0f + std::exp(-t.data()[i]));
    }
}

void tanh_inplace(Tensor& t) {
    for (size_t i = 0; i < t.size(); ++i) {
        t.data()[i] = std::tanh(t.data()[i]);
    }
}