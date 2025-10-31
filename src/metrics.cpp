#include "metrics.hpp"
#include <algorithm>

float accuracy(const Tensor& pred, const Tensor& target) {
    size_t correct = 0;
    size_t total = pred.shape()[0];
    for (size_t i = 0; i < total; ++i) {
        size_t pred_label = 0;
        float max_val = pred(i, 0);
        for (size_t j = 1; j < pred.shape()[1]; ++j) {
            if (pred(i, j) > max_val) {
                max_val = pred(i, j);
                pred_label = j;
            }
        }
        if (pred_label == static_cast<size_t>(target(i, 0))) correct++;
    }
    return static_cast<float>(correct) / total;
}