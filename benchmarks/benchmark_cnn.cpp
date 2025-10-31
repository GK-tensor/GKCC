#include "../src/models.hpp"
#include "../src/optimizers.hpp"
#include "../src/loss.hpp"
#include <random>
#include <chrono>
#include <iostream>
#include <sched.h>

int main() {
    // CPU pinning
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int i = 0; i < 4; ++i) {
        CPU_SET(i, &cpuset);
    }
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);

    // MNIST-like data: 1000 samples, 28x28 images, 10 classes
    size_t num_samples = 1000;
    size_t batch_size = 100;
    int epochs = 5;
    size_t height = 28, width = 28, channels = 1, num_classes = 10;

    // Random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Tensor X({num_samples, channels, height, width});
    for (size_t i = 0; i < X.size(); ++i) {
        X.data()[i] = dist(gen);
    }

    Tensor y({num_samples, num_classes});
    std::uniform_int_distribution<size_t> label_dist(0, num_classes - 1);
    for (size_t i = 0; i < num_samples; ++i) {
        size_t label = label_dist(gen);
        y(i, label) = 1.0f;
    }

    // Build CNN
    CNN model;
    model.add_layer(std::make_unique<gkcc::Conv2D>(channels, 32, 3, 1, 1));
    model.add_layer(std::make_unique<gkcc::MaxPool2D>(2, 2));
    model.add_layer(std::make_unique<gkcc::Conv2D>(32, 64, 3, 1, 1));
    model.add_layer(std::make_unique<gkcc::MaxPool2D>(2, 2));
    model.add_layer(std::make_unique<gkcc::Flatten>());
    model.add_layer(std::make_unique<gkcc::Dense>(64 * 7 * 7, 128));
    model.add_layer(std::make_unique<gkcc::Dense>(128, num_classes));

    AdamW optimizer(0.001f);

    auto start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epoch_loss = 0.0f;
        for (size_t i = 0; i < num_samples; i += batch_size) {
            size_t end = std::min(i + batch_size, num_samples);
            // For simplicity, process full batch
            Tensor X_batch = X; // copy
            Tensor y_batch = y;

            Tensor output = model.forward(X_batch);
            float loss = mse_loss(output, y_batch);
            epoch_loss += loss;

            Tensor grad = mse_backward(output, y_batch);
            model.backward(grad);

            auto params = model.parameters();
            auto grad_params = model.grad_parameters();
            for (size_t p = 0; p < params.size(); ++p) {
                optimizer.step(*params[p], *grad_params[p]);
            }
        }
        std::cout << "Epoch " << epoch << " loss: " << epoch_loss / (num_samples / batch_size) << std::endl;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "GKCC CNN training time: " << diff.count() << " s" << std::endl;

    return 0;
}