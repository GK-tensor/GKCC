#include "../src/matrix_ops.hpp"
#include "../src/tensor.hpp"
#include <chrono>
#include <iostream>
#include <vector>

int main() {
    size_t n = 1000000; // 1M elements

    Tensor A({1, n});
    Tensor B({1, n});
    Tensor C({1, n});

    std::fill(A.data(), A.data() + A.size(), 1.0f);
    std::fill(B.data(), B.data() + B.size(), 1.0f);

    auto start = std::chrono::high_resolution_clock::now();
    vector_add_simd(A.data(), B.data(), C.data(), n);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    std::cout << "GKCC SIMD vector add time for " << n << " elements: " << diff.count() << " s" << std::endl;

    return 0;
}