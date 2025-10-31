#include "../src/models.hpp"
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
    size_t seq_len = 10;
    size_t d_model = 64;

    SelfAttention attn(d_model);

    Tensor input({seq_len, d_model});
    std::srand(42);
    for (size_t i = 0; i < input.size(); ++i) {
        input.data()[i] = (std::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
    }

    auto start = std::chrono::high_resolution_clock::now();
    Tensor output = attn.forward(input, seq_len);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    std::cout << "SelfAttention forward time: " << diff.count() << " s" << std::endl;

    return 0;
}