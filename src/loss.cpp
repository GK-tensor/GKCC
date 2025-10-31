#include "loss.hpp"

float mse_loss(const Tensor& pred, const Tensor& target) {
    float sum = 0.0f;
    size_t n = pred.size();
    for (size_t i = 0; i < n; ++i) {
        float diff = pred.data()[i] - target.data()[i];
        sum += diff * diff;
    }
    return sum / n;
}

Tensor mse_backward(const Tensor& pred, const Tensor& target) {
    Tensor grad(pred.shape());
    size_t n = pred.size();
    for (size_t i = 0; i < n; ++i) {
        grad.data()[i] = 2.0f * (pred.data()[i] - target.data()[i]) / n;
    }
    return grad;
}