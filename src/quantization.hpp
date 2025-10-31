#ifndef QUANTIZATION_HPP
#define QUANTIZATION_HPP

#include "tensor.hpp"

namespace gkcc {

class Quantizer {
public:
    static Tensor quantize_int8(const Tensor& input, float scale, int zero_point);
    static Tensor dequantize_int8(const Tensor& quantized, float scale, int zero_point);
    static std::pair<float, int> compute_scale_zero_point(const Tensor& input, int bits = 8);
};

} // namespace gkcc

#endif