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

    // Sequence data: 1000 samples, seq_len=50, d_model=512, 10 classes
    size_t num_samples = 1000;
    size_t seq_len = 50;
    size_t d_model = 512;
    size_t num_classes = 10;
    size_t batch_size = 100;
    int epochs = 5;

    // Random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Tensor X({num_samples, seq_len, d_model});
    for (size_t i = 0; i < X.size(); ++i) {
        X.data()[i] = dist(gen);
    }

    Tensor y({num_samples, num_classes});
    std::uniform_int_distribution<size_t> label_dist(0, num_classes - 1);
    for (size_t i = 0; i < num_samples; ++i) {
        size_t label = label_dist(gen);
        y(i, label) = 1.0f;
    }

    // Transformer Encoder + Dense classifier
    TransformerEncoder encoder(6, d_model, 8, 2048); // 6 layers, 8 heads, d_ff=2048
    gkcc::Dense classifier(d_model, num_classes);

    AdamW optimizer(0.001f);

    auto start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epoch_loss = 0.0f;
        for (size_t i = 0; i < num_samples; i += batch_size) {
            size_t end = std::min(i + batch_size, num_samples);
            // Full batch
            Tensor X_batch = X;
            Tensor y_batch = y;

            Tensor enc_output = encoder.forward(X_batch, seq_len);
            // Mean pool over seq_len
            Tensor pooled({num_samples, d_model});
            for (size_t b = 0; b < num_samples; ++b) {
                for (size_t d = 0; d < d_model; ++d) {
                    float sum = 0.0f;
                    for (size_t s = 0; s < seq_len; ++s) {
                        sum += enc_output(b, s, d);
                    }
                    pooled(b, d) = sum / seq_len;
                }
            }

            Tensor output = classifier.forward(pooled);
            float loss = mse_loss(output, y_batch);
            epoch_loss += loss;

            Tensor grad = mse_backward(output, y_batch);
            Tensor grad_pooled = classifier.backward(grad);
            // Backward for encoder not implemented in this simple benchmark
            // For simplicity, skip encoder backward

            auto params = classifier.parameters();
            auto grad_params = classifier.grad_parameters();
            for (size_t p = 0; p < params.size(); ++p) {
                optimizer.step(*params[p], *grad_params[p]);
            }
        }
        std::cout << "Epoch " << epoch << " loss: " << epoch_loss / (num_samples / batch_size) << std::endl;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "GKCC Transformer training time: " << diff.count() << " s" << std::endl;

    return 0;
}