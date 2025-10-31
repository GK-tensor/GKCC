#include "../src/matrix_ops.hpp"
#include "../src/tensor.hpp"
#include "../src/cpu_info.hpp"
#include "../src/adaptive_config.hpp"
#include "../src/models.hpp"
#include "../src/optimizers.hpp"
#include "../src/loss.hpp"
#include <chrono>
#include <iostream>
#include <vector>
#include <iomanip>
#include <sstream>
#include <cstdlib>

struct BenchmarkResult {
    std::string operation;
    std::string size;
    double gkcc_time;
    double pytorch_time;
    double gkcc_gflops;
    double pytorch_gflops;
};

std::string run_command(const std::string& cmd) {
    char buffer[128];
    std::string result = "";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        result += buffer;
    }
    pclose(pipe);
    return result;
}

double extract_time(const std::string& output, const std::string& pattern) {
    size_t pos = output.find(pattern);
    if (pos == std::string::npos) return 0.0;
    pos += pattern.length();
    size_t end = output.find(" ", pos);
    if (end == std::string::npos) end = output.length();
    std::string time_str = output.substr(pos, end - pos);
    return std::stod(time_str);
}

int main() {
    std::cerr << "Starting benchmark_all" << std::endl;
    std::vector<BenchmarkResult> results;

    // GEMM benchmarks
    std::vector<size_t> gemm_sizes = {50, 100};
    for (size_t n : gemm_sizes) {
        double flops = 2.0 * n * n * n;

        // GKCC
        auto start = std::chrono::high_resolution_clock::now();
        Tensor A({n, n}), B({n, n}), C({n, n});
        std::fill(A.data(), A.data() + A.size(), 1.0f);
        std::fill(B.data(), B.data() + B.size(), 1.0f);
        CPUInfo cpu = get_cpu_info();
        AdaptiveConfig config = get_adaptive_config(cpu);
        gemm(A, B, C, config);
        double gkcc_time = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
        double gkcc_gflops = flops / gkcc_time / 1e9;
        std::cerr << "GKCC done for " << n << std::endl;

        // PyTorch
        std::string cmd = "python3 benchmarks/pytorch_benchmark.py";
        std::string output = run_command(cmd);
        std::cerr << "PyTorch output: " << output << std::endl;
        double pytorch_time = extract_time(output, "PyTorch GEMM time for " + std::to_string(n) + "x" + std::to_string(n) + ": ");
        double pytorch_gflops = flops / pytorch_time / 1e9;
        std::cerr << "PyTorch done for " << n << std::endl;

        results.push_back({"GEMM", std::to_string(n) + "x" + std::to_string(n), gkcc_time, pytorch_time, gkcc_gflops, pytorch_gflops});
        std::cerr << "Pushed result for " << n << std::endl;
    }

    std::cerr << "GEMM loop done" << std::endl;

    // std::cout << "Starting training benchmarks" << std::endl;
    // Training benchmarks
    // std::vector<std::tuple<size_t, size_t, size_t>> train_configs = {{100, 10, 5}, {1000, 50, 10}};
    // for (auto [num_samples, input_size, output_size] : train_configs) {
        // Approximate flops for training (rough estimate)
        // double flops = 2.0 * num_samples * input_size * output_size * 10; // 10 epochs

        // GKCC
        // auto start = std::chrono::high_resolution_clock::now();
        // Simulate training
        // Linear model(input_size, output_size);
        // SGD optimizer(0.01);
        // Tensor X({num_samples, input_size}), y({num_samples, output_size});
        // std::fill(X.data(), X.data() + X.size(), 1.0f);
        // std::fill(y.data(), y.data() + y.size(), 1.0f);
        // for (int epoch = 0; epoch < 1; ++epoch) {
        //     Tensor output = model.forward(X);
        //     Tensor grad = mse_backward(output, y);
        //     model.backward(X, grad);
        //     optimizer.step(model.weights(), model.grad_weights());
        //     optimizer.step(model.bias(), model.grad_bias());
        // }
        // double gkcc_time = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
        // double gkcc_gflops = flops / gkcc_time / 1e9;

        // PyTorch
        // std::string cmd = "python3 benchmarks/pytorch_training_benchmark.py";
        // std::string output = run_command(cmd);
        // double pytorch_time = extract_time(output, "PyTorch training time: ");
        // double pytorch_gflops = flops / pytorch_time / 1e9;

        // results.push_back({"Training", std::to_string(num_samples) + "x" + std::to_string(input_size) + "x" + std::to_string(output_size), gkcc_time, pytorch_time, gkcc_gflops, pytorch_gflops});
    // }

    // Attention benchmarks
    // std::vector<size_t> attn_sizes = {5};
    // for (size_t seq_len : attn_sizes) {
        // size_t d_model = 64;
        // double flops = 2.0 * seq_len * seq_len * d_model; // Attention approx

        // GKCC
        // auto start = std::chrono::high_resolution_clock::now();
        // SelfAttention attn(d_model);
        // Tensor input({seq_len, d_model});
        // std::fill(input.data(), input.data() + input.size(), 1.0f);
        // Tensor output = attn.forward(input, seq_len);
        // double gkcc_time = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
        // double gkcc_gflops = flops / gkcc_time / 1e9;

        // PyTorch (no direct, use training proxy)
        // double pytorch_time = 0.0; // Placeholder
        // double pytorch_gflops = 0.0;

        // results.push_back({"Attention", std::to_string(seq_len) + "x" + std::to_string(d_model), gkcc_time, pytorch_time, gkcc_gflops, pytorch_gflops});
    // }

    std::cerr << "Printing table, results size: " << results.size() << std::endl;
    // Output table
    std::cout << std::left << std::setw(15) << "Operation" << std::setw(15) << "Size" << std::setw(15) << "GKCC Time(s)" << std::setw(15) << "PyTorch Time(s)" << std::setw(15) << "GKCC GFlops" << std::setw(15) << "PyTorch GFlops" << std::endl;
    std::cout << std::string(90, '-') << std::endl;
    for (const auto& res : results) {
        std::cout << std::left << std::setw(15) << res.operation << std::setw(15) << res.size << std::setw(15) << std::fixed << std::setprecision(4) << res.gkcc_time << std::setw(15) << res.pytorch_time << std::setw(15) << res.gkcc_gflops << std::setw(15) << res.pytorch_gflops << std::endl;
    }

    std::cerr << "Done" << std::endl;
    return 0;
}