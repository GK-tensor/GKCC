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

    // GAN data: 1000 real samples, noise dim=100, image 28x28x1
    size_t num_samples = 1000;
    size_t noise_dim = 100;
    size_t batch_size = 100;
    int epochs = 5;
    size_t height = 28, width = 28, channels = 1;

    // Random real data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Tensor real_images({num_samples, channels, height, width});
    for (size_t i = 0; i < real_images.size(); ++i) {
        real_images.data()[i] = dist(gen);
    }

    Generator generator;
    Discriminator discriminator;

    AdamW opt_g(0.001f);
    AdamW opt_d(0.001f);

    auto start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epoch_d_loss = 0.0f;
        float epoch_g_loss = 0.0f;
        for (size_t i = 0; i < num_samples; i += batch_size) {
            size_t end = std::min(i + batch_size, num_samples);
            // Full batch
            Tensor real_batch = real_images;

            // Train Discriminator
            Tensor noise({batch_size, noise_dim});
            for (size_t j = 0; j < noise.size(); ++j) {
                noise.data()[j] = dist(gen);
            }
            Tensor fake_images = generator.forward(noise);

            Tensor d_real = discriminator.forward(real_batch);
            Tensor d_fake = discriminator.forward(fake_images);

            Tensor real_labels({batch_size, 1});
            real_labels.fill(1.0f);
            Tensor fake_labels({batch_size, 1});
            fake_labels.fill(0.0f);

            float d_loss = mse_loss(d_real, real_labels) + mse_loss(d_fake, fake_labels);
            epoch_d_loss += d_loss;

            Tensor grad_d_real = mse_backward(d_real, real_labels);
            Tensor grad_d_fake = mse_backward(d_fake, fake_labels);
            // For simplicity, backward on real only
            discriminator.backward(grad_d_real);

            auto d_params = discriminator.parameters();
            auto d_grad_params = discriminator.grad_parameters();
            for (size_t p = 0; p < d_params.size(); ++p) {
                opt_d.step(*d_params[p], *d_grad_params[p]);
            }

            // Train Generator
            Tensor g_output = discriminator.forward(fake_images);
            Tensor g_labels({batch_size, 1});
            g_labels.fill(1.0f); // fool discriminator
            float g_loss = mse_loss(g_output, g_labels);
            epoch_g_loss += g_loss;

            Tensor grad_g = mse_backward(g_output, g_labels);
            discriminator.backward(grad_g); // backward through disc
            generator.backward(discriminator.backward(grad_g)); // chain

            auto g_params = generator.parameters();
            auto g_grad_params = generator.grad_parameters();
            for (size_t p = 0; p < g_params.size(); ++p) {
                opt_g.step(*g_params[p], *g_grad_params[p]);
            }
        }
        std::cout << "Epoch " << epoch << " D loss: " << epoch_d_loss / (num_samples / batch_size)
                  << " G loss: " << epoch_g_loss / (num_samples / batch_size) << std::endl;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "GKCC GAN training time: " << diff.count() << " s" << std::endl;

    return 0;
}