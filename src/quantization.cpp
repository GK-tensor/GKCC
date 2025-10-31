#include "quantization.hpp"
#include <algorithm>
#include <cmath>

namespace gkcc {

Tensor Quantizer::quantize_int8(const Tensor& input, float scale, int zero_point) {
    Tensor quantized(input.shape());
    for (size_t i = 0; i < input.size(); ++i) {
        float val = input.data()[i] / scale + zero_point;
        val = std::max(0.0f, std::min(255.0f, val));
        quantized.data()[i] = (int8_t)val;
    }
    return quantized;
}

Tensor Quantizer::dequantize_int8(const Tensor& quantized, float scale, int zero_point) {
    Tensor dequantized(quantized.shape());
    for (size_t i = 0; i < quantized.size(); ++i) {
        float val = (int8_t)quantized.data()[i];
        dequantized.data()[i] = (val - zero_point) * scale;
    }
    return dequantized;
}

std::pair<float, int> Quantizer::compute_scale_zero_point(const Tensor& input, int bits) {
    float min_val = *std::min_element(input.data(), input.data() + input.size());
    float max_val = *std::max_element(input.data(), input.data() + input.size());
    float range = max_val - min_val;
    float scale = range / (1 << bits);
    int zero_point = std::round(-min_val / scale);
    return {scale, zero_point};
}

} // namespace gkcc