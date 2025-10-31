CXX = g++
CXXFLAGS = -std=c++17 -O3 -march=native

SRC = src/cpu_info.cpp src/tensor.cpp src/matrix_ops.cpp src/adaptive_config.cpp src/models.cpp src/optimizers.cpp src/loss.cpp src/metrics.cpp src/layers.cpp src/data_loaders.cpp src/quantization.cpp src/distributed.cpp
OBJ = $(SRC:.cpp=.o)

all: benchmark_matmul benchmark_tensor_ops benchmark_training benchmark_attention benchmark_fusion benchmark_activation_fusion benchmark_all benchmark_cnn benchmark_transformer benchmark_gan benchmark_rnn benchmark_lstm

benchmark_matmul: $(OBJ) benchmarks/benchmark_matmul.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_tensor_ops: $(OBJ) benchmarks/benchmark_tensor_ops.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_training: $(OBJ) benchmarks/benchmark_training.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_attention: $(OBJ) benchmarks/benchmark_attention.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_fusion: $(OBJ) benchmarks/benchmark_fusion.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_activation_fusion: $(OBJ) benchmarks/benchmark_activation_fusion.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_all: $(OBJ) benchmarks/benchmark_all.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_cnn: $(OBJ) benchmarks/benchmark_cnn.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_transformer: $(OBJ) benchmarks/benchmark_transformer.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_gan: $(OBJ) benchmarks/benchmark_gan.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_rnn: $(OBJ) benchmarks/benchmark_rnn.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

benchmark_lstm: $(OBJ) benchmarks/benchmark_lstm.cpp
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) benchmark_matmul benchmark_tensor_ops benchmark_training benchmark_attention benchmark_fusion benchmark_activation_fusion benchmark_all benchmark_cnn benchmark_transformer benchmark_gan benchmark_rnn benchmark_lstm