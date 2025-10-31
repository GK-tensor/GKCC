#ifndef MATRIX_OPS_HPP
#define MATRIX_OPS_HPP

#include "tensor.hpp"
#include "adaptive_config.hpp"
#include <cstddef>
#include <functional>

void gemm(const Tensor& A, const Tensor& B, Tensor& C, const AdaptiveConfig& config = AdaptiveConfig{64, 8, true, false});

// Kernel fusion: GEMM with bias addition
void gemm_bias(const Tensor& A, const Tensor& B, Tensor& C, const Tensor& bias, const AdaptiveConfig& config = AdaptiveConfig{64, 8, true, false});

// Kernel fusion: GEMM with bias and activation
void gemm_bias_activation(const Tensor& A, const Tensor& B, Tensor& C, const Tensor& bias, std::function<float(float)> activation, const AdaptiveConfig& config = AdaptiveConfig{64, 8, true, false});

// SIMD example: vectorized add
void vector_add_simd(const float* a, const float* b, float* c, size_t n);

Tensor softmax(const Tensor& input);

Tensor transpose(const Tensor& t);

// Activation functions
void sigmoid_inplace(Tensor& t);
void tanh_inplace(Tensor& t);

#endif