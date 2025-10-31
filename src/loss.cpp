#include "loss.hpp"
#include <cmath>
#include <limits>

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

float cross_entropy_loss(const Tensor& pred, const Tensor& target) {
    // pred: (batch, classes), logits
    // target: (batch, classes), one-hot
    size_t batch_size = pred.shape()[0];
    size_t num_classes = pred.shape()[1];
    float total_loss = 0.0f;

    for (size_t b = 0; b < batch_size; ++b) {
        // Compute softmax for stability
        float max_val = -std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < num_classes; ++c) {
            max_val = std::max(max_val, pred(b, c));
        }
        float sum_exp = 0.0f;
        for (size_t c = 0; c < num_classes; ++c) {
            sum_exp += std::exp(pred(b, c) - max_val);
        }
        for (size_t c = 0; c < num_classes; ++c) {
            float prob = std::exp(pred(b, c) - max_val) / sum_exp;
            if (target(b, c) > 0.0f) {
                total_loss -= std::log(prob + 1e-8f);  // Avoid log(0)
            }
        }
    }
    return total_loss / batch_size;
}

Tensor cross_entropy_backward(const Tensor& pred, const Tensor& target) {
    // Grad = softmax(pred) - target
    Tensor grad(pred.shape());
    size_t batch_size = pred.shape()[0];
    size_t num_classes = pred.shape()[1];

    for (size_t b = 0; b < batch_size; ++b) {
        // Compute softmax
        float max_val = -std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < num_classes; ++c) {
            max_val = std::max(max_val, pred(b, c));
        }
        float sum_exp = 0.0f;
        for (size_t c = 0; c < num_classes; ++c) {
            sum_exp += std::exp(pred(b, c) - max_val);
        }
        for (size_t c = 0; c < num_classes; ++c) {
            float prob = std::exp(pred(b, c) - max_val) / sum_exp;
            grad(b, c) = (prob - target(b, c)) / batch_size;
        }
    }
    return grad;
}