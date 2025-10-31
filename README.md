# GKCC: High-Performance C++ Machine Learning Library

GKCC is a high-performance C++ machine learning library optimized for CPU cache usage, minimizing RAM, and maximizing speed for model training. It provides efficient implementations of common ML operations using SIMD intrinsics, adaptive algorithms, and multi-threading.

## Requirements

- C++17 compatible compiler (g++ 7+)
- CMake 3.10+
- Python 3 (for benchmarks)
- PyTorch (for comparison benchmarks)

## Architecture

GKCC uses a modular architecture:

- **Tensor**: Cache-aligned memory management with SIMD operations
- **Matrix Ops**: Blocked GEMM with prefetching and threading
- **Models**: Neural network layers (Linear, RNN, Attention)
- **Optimizers**: Gradient descent variants
- **Loss/Metrics**: Training utilities

## Features

- **Cache-Optimized Tensor Operations**: Contiguous memory with fixed blocks.
- **Blocked Matrix Operations**: GEMM with L1/L2 cache exploitation.
- **SIMD Vectorization**: AVX/AVX-512 intrinsics.
- **In-Place Operations**: Streaming data processing.
- **Prefetching**: Proactive cache loading.
- **Adaptive Algorithms**: Block sizes and prefetch based on CPU features.
- **Multi-Threading with NUMA Awareness**: Parallel execution with CPU affinity.
- **Layers**: Dense, Conv2D, MaxPool2D, Flatten, Dropout, BatchNorm.
- **Models**: Linear, RNN, Self-Attention, SimpleRNN, LSTM, CNN, TransformerEncoder, TransformerDecoder, Generator, Discriminator.
- **Optimizers**: SGD, AdamW, RMSProp, Adam, AdaGrad.
- **Loss Functions**: MSE, Cross-Entropy.
- **Metrics**: Accuracy.
- **Data Loaders**: CSV, BMP images.
- **Serialization**: Save/load model parameters.
- **Quantization**: INT8 quantization for inference.
- **Distributed Training**: Stubs for multi-device training.

## Build Instructions

Using Makefile:

```bash
make all
```

Or using CMake:

```bash
mkdir build
cd build
cmake ..
make
```

## API Documentation

### Tensor Class

```cpp
#include "src/tensor.hpp"

Tensor t({100, 200}); // 2D tensor 100x200
Tensor t({1000}); // 1D tensor

// Access
t(0, 1) = 5.0f; // 2D access
t[0] = 1.0f; // 1D access

// Operations
t.fill(0.0f);
t.add_inplace(other);
t.scale_inplace(2.0f);
t.relu_inplace();
t.softmax_inplace();
```

### Matrix Operations

```cpp
#include "src/matrix_ops.hpp"

Tensor A({100, 200}), B({200, 50}), C({100, 50});
gemm(A, B, C, config); // C = A * B

Tensor D({100, 50});
gemm_bias(A, B, D, bias, config); // D = A * B + bias

Tensor E({100, 50});
gemm_bias_activation(A, B, E, bias, relu_func, config); // D = relu(A * B + bias)
```

### Layers

```cpp
#include "src/layers.hpp"

Dense dense(784, 128);
Tensor input({batch_size, 784});
Tensor output = dense.forward(input);

Conv2D conv(1, 32, 3, 1, 1); // in_c, out_c, kernel, stride, padding
Tensor conv_input({batch, 1, 28, 28});
Tensor conv_output = conv.forward(conv_input);

MaxPool2D pool(2, 2);
Tensor pool_output = pool.forward(conv_output);

Flatten flatten;
Tensor flat = flatten.forward(pool_output);

Dropout dropout(0.5);
Tensor dropout_output = dropout.forward(flat);
```

### Models

```cpp
#include "src/models.hpp"

Linear model(784, 10);
Tensor input({batch_size, 784});
Tensor output = model.forward(input);
Tensor grad({batch_size, 10});
model.backward(input, grad);

CNN cnn;
cnn.add_layer(std::make_unique<Conv2D>(1, 32, 3));
cnn.add_layer(std::make_unique<MaxPool2D>(2));
cnn.add_layer(std::make_unique<Flatten>());
cnn.add_layer(std::make_unique<Dense>(32*14*14, 10));
Tensor cnn_output = cnn.forward(input);
cnn.save("model.bin");
cnn.load("model.bin");

RNN rnn(100, 50);
Tensor seq_input({seq_len, batch_size, 100});
Tensor rnn_output({seq_len, batch_size, 50});
rnn.forward(seq_input, rnn_output);

SelfAttention attn(64);
Tensor attn_input({seq_len, 64});
Tensor attn_output = attn.forward(attn_input, seq_len);

AdamW optimizer(0.001);
optimizer.step(param, grad);

auto data = CSVLoader::load_csv("data.csv");
Tensor image = ImageLoader::load_bmp("image.bmp");

auto [scale, zp] = Quantizer::compute_scale_zero_point(tensor);
Tensor quantized = Quantizer::quantize_int8(tensor, scale, zp);

int rank = DistributedTrainer::get_rank();
```

### Optimizers

```cpp
#include "src/optimizers.hpp"

SGD optimizer(0.01f);
optimizer.step(model.weights(), model.grad_weights());
optimizer.step(model.bias(), model.grad_bias());
```

### Loss and Metrics

```cpp
#include "src/loss.hpp"
#include "src/metrics.hpp"

float loss = mse_loss(predictions, targets);
Tensor grad = mse_backward(predictions, targets);

float acc = accuracy(predictions, targets);
```

## Benchmarks

Run benchmarks:

```bash
./benchmark_matmul          # Matrix multiplication performance
./benchmark_tensor_ops      # SIMD tensor operations
./benchmark_training        # RNN/Linear training
./benchmark_attention       # Self-attention performance
./benchmark_fusion          # GEMM + bias fusion
./benchmark_activation_fusion # GEMM + bias + activation fusion
./benchmark_all             # Comprehensive comparison with PyTorch
```

Additional benchmarks can be created for Transformer and GAN models.

Compare with PyTorch:

```bash
python3 benchmarks/pytorch_benchmark.py
python3 benchmarks/pytorch_training_benchmark.py
```

## Contributing

Contributions are welcome! Please follow these guidelines:

- Fork the repository
- Create a feature branch
- Add tests for new functionality
- Ensure code compiles with `make`
- Run benchmarks to verify performance
- Submit a pull request

## License

MIT License