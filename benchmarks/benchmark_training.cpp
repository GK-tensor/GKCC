#include "../src/models.hpp"
#include "../src/optimizers.hpp"
#include "../src/loss.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <sched.h>

int main() {
    // CPU pinning to dedicate cores 0-3 for isolation
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int i = 0; i < 4; ++i) {
        CPU_SET(i, &cpuset);
    }
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);

    // Simulated ImageNet-scale data: 10000 samples, 10000 features, 1000 classes
    size_t num_samples = 10000;
    size_t input_size = 10000;
    size_t output_size = 1000;
    size_t batch_size = 1000;
    int epochs = 5;

    // Random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Tensor X({num_samples, input_size});
    for (size_t i = 0; i < X.size(); ++i) {
        X.data()[i] = dist(gen);
    }

    Tensor y({num_samples, output_size});
    std::uniform_int_distribution<size_t> label_dist(0, output_size - 1);
    for (size_t i = 0; i < num_samples; ++i) {
        size_t label = label_dist(gen);
        y(i, label) = 1.0f;
    }

    Linear model(input_size, output_size);
    SGD optimizer(0.01f);

    auto start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epoch_loss = 0.0f;
        for (size_t i = 0; i < num_samples; i += batch_size) {
            size_t end = std::min(i + batch_size, num_samples);
            // For simplicity, process full batch
            Tensor X_batch = X; // copy, but in real, slice
            Tensor y_batch = y;

            Tensor output = model.forward(X_batch);
            float loss = mse_loss(output, y_batch);
            epoch_loss += loss;

            Tensor grad = mse_backward(output, y_batch);
            model.backward(X_batch, grad);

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