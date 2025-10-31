#include "../src/models.hpp"
#include "../src/optimizers.hpp"
#include <memory>
#include "../src/loss.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <sched.h>
#include <cmath>

int main() {
    // CPU pinning to dedicate cores 0-3 for isolation
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int i = 0; i < 4; ++i) {
        CPU_SET(i, &cpuset);
    }
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);

    // Simulated data: 1000 samples, 1000 features, 100 classes
    size_t num_samples = 1000;
    size_t input_size = 1000;
    size_t output_size = 100;
    size_t batch_size = 100;
    int epochs = 5;

    // Random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);  // Normal like PyTorch

    Tensor X({num_samples, input_size});
    for (size_t i = 0; i < X.size(); ++i) {
        X.data()[i] = dist(gen);
    }

    // Data normalization
    float mean = 0.0f, std = 0.0f;
    for (size_t i = 0; i < X.size(); ++i) {
        mean += X.data()[i];
    }
    mean /= X.size();
    for (size_t i = 0; i < X.size(); ++i) {
        float diff = X.data()[i] - mean;
        std += diff * diff;
    }
    std = sqrt(std / X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        X.data()[i] = (X.data()[i] - mean) / std;
    }

    Tensor y({num_samples, output_size});
    std::uniform_int_distribution<size_t> label_dist(0, output_size - 1);
    for (size_t i = 0; i < num_samples; ++i) {
        size_t label = label_dist(gen);
        y(i, label) = 1.0f;
    }

    Linear model(input_size, output_size);
    Adam optimizer(0.001f);  // Use Adam for advanced optimization

    auto start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epoch_loss = 0.0f;
        for (size_t i = 0; i < num_samples; i += batch_size) {
            size_t current_batch_size = std::min(batch_size, num_samples - i);
            // Create batch tensors
            Tensor X_batch({current_batch_size, input_size});
            Tensor y_batch({current_batch_size, output_size});
            for (size_t b = 0; b < current_batch_size; ++b) {
                for (size_t f = 0; f < input_size; ++f) {
                    X_batch(b, f) = X(i + b, f);
                }
                for (size_t c = 0; c < output_size; ++c) {
                    y_batch(b, c) = y(i + b, c);
                }
            }

            Tensor output = model.forward(X_batch);
            float loss = cross_entropy_loss(output, y_batch);
            epoch_loss += loss;

            Tensor grad = cross_entropy_backward(output, y_batch);
            model.backward(X_batch, grad);

            // Gradient clipping
            float clip_norm = 1.0f;
            auto clip_tensor = [&](Tensor& t) {
                float norm = 0.0f;
                for (size_t j = 0; j < t.size(); ++j) {
                    norm += t.data()[j] * t.data()[j];
                }
                norm = std::sqrt(norm);
                if (norm > clip_norm) {
                    float scale = clip_norm / norm;
                    for (size_t j = 0; j < t.size(); ++j) {
                        t.data()[j] *= scale;
                    }
                }
            };
            clip_tensor(model.grad_weights());
            clip_tensor(model.grad_bias());

            optimizer.step(model.weights(), model.grad_weights());
            optimizer.step(model.bias(), model.grad_bias());
        }
        std::cout << "Epoch " << epoch << " loss: " << epoch_loss / (num_samples / batch_size) << std::endl;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "GKCC training time: " << diff.count() << " s" << std::endl;

    return 0;
}