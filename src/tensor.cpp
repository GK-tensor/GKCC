#include "tensor.hpp"
#include "adaptive_config.hpp"
#include "cpu_info.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <cmath>
#include <immintrin.h>

Tensor::Tensor(const std::vector<size_t>& shape) : shape_(shape), data_(nullptr) {
    size_ = 1;
    for (auto dim : shape_) {
        size_ *= dim;
    }
    allocate_memory();
}

Tensor::Tensor(const Tensor& other) : shape_(other.shape_), data_(nullptr) {
    size_ = other.size_;
    allocate_memory();
    std::memcpy(data_, other.data_, size_ * sizeof(float));
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), size_(other.size_), data_(other.data_) {
    other.size_ = 0;
    other.data_ = nullptr;
}

Tensor::~Tensor() {
    if (data_) {
        std::free(data_);
    }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (data_) std::free(data_);
        shape_ = other.shape_;
        size_ = other.size_;
        allocate_memory();
        std::memcpy(data_, other.data_, size_ * sizeof(float));
    }
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (data_) std::free(data_);
        shape_ = std::move(other.shape_);
        size_ = other.size_;
        data_ = other.data_;
        other.size_ = 0;
        other.data_ = nullptr;
    }
    return *this;
}

float& Tensor::operator[](size_t index) {
    if (index >= size_) {
        throw std::out_of_range("Index out of range");
    }
    return data_[index];
}

const float& Tensor::operator[](size_t index) const {
    if (index >= size_) {
        throw std::out_of_range("Index out of range");
    }
    return data_[index];
}

float& Tensor::operator()(size_t i, size_t j) {
    return data_[i * shape_[1] + j];
}

const float& Tensor::operator()(size_t i, size_t j) const {
    return data_[i * shape_[1] + j];
}

float& Tensor::operator()(size_t i, size_t j, size_t k) {
    size_t index = i * shape_[1] * shape_[2] + j * shape_[2] + k;
    return data_[index];
}

const float& Tensor::operator()(size_t i, size_t j, size_t k) const {
    size_t index = i * shape_[1] * shape_[2] + j * shape_[2] + k;
    return data_[index];
}

float& Tensor::operator()(size_t i, size_t j, size_t k, size_t l) {
    size_t index = i * shape_[1] * shape_[2] * shape_[3] + j * shape_[2] * shape_[3] + k * shape_[3] + l;
    return data_[index];
}

const float& Tensor::operator()(size_t i, size_t j, size_t k, size_t l) const {
    size_t index = i * shape_[1] * shape_[2] * shape_[3] + j * shape_[2] * shape_[3] + k * shape_[3] + l;
    return data_[index];
}

float& Tensor::operator()(const std::vector<size_t>& indices) {
    size_t index = 0;
    size_t stride = 1;
    for (int i = shape_.size() - 1; i >= 0; --i) {
        index += indices[i] * stride;
        stride *= shape_[i];
    }
    return data_[index];
}

const float& Tensor::operator()(const std::vector<size_t>& indices) const {
    size_t index = 0;
    size_t stride = 1;
    for (int i = shape_.size() - 1; i >= 0; --i) {
        index += indices[i] * stride;
        stride *= shape_[i];
    }
    return data_[index];
}

size_t Tensor::size() const {
    if (size_ == 0) {
        size_t total = 1;
        for (auto s : shape_) total *= s;
        return total;
    }
    return size_;
}



void Tensor::fill(float value) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::fill_n(data_, size_, value);
}

void Tensor::copy_from(const Tensor& other) {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Shape mismatch");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::memcpy(data_, other.data_, size_ * sizeof(float));
}

void Tensor::add(const Tensor& other) {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Shape mismatch");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < size_; ++i) {
        data_[i] += other.data_[i];
    }
}

void Tensor::multiply(const Tensor& other) {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Shape mismatch");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < size_; ++i) {
        data_[i] *= other.data_[i];
    }
}

void Tensor::scale(float factor) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < size_; ++i) {
        data_[i] *= factor;
    }
}

void Tensor::add_inplace(const Tensor& other) {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Shape mismatch");
    }
    static AdaptiveConfig config = get_adaptive_config(get_cpu_info());
    std::lock_guard<std::mutex> lock(mutex_);
    size_t i = 0;
    size_t vec_size = 8;
    for (; i + vec_size <= size_; i += vec_size) {
        __builtin_prefetch(&data_[i + config.prefetch_distance], 0, 3);
        __m256 a = _mm256_load_ps(&data_[i]);
        __m256 b = _mm256_load_ps(&other.data_[i]);
        __m256 result = _mm256_add_ps(a, b);
        _mm256_store_ps(&data_[i], result);
    }
    for (; i < size_; ++i) {
        data_[i] += other.data_[i];
    }
}

void Tensor::multiply_inplace(const Tensor& other) {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Shape mismatch");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    size_t i = 0;
    for (; i + 8 <= size_; i += 8) {
        __builtin_prefetch(&data_[i + 64], 0, 3);
        __m256 a = _mm256_load_ps(&data_[i]);
        __m256 b = _mm256_load_ps(&other.data_[i]);
        __m256 result = _mm256_mul_ps(a, b);
        _mm256_store_ps(&data_[i], result);
    }
    for (; i < size_; ++i) {
        data_[i] *= other.data_[i];
    }
}

void Tensor::scale_inplace(float factor) {
    std::lock_guard<std::mutex> lock(mutex_);
    __m256 factor_vec = _mm256_set1_ps(factor);
    size_t i = 0;
    for (; i + 8 <= size_; i += 8) {
        __builtin_prefetch(&data_[i + 64], 0, 3);
        __m256 val = _mm256_load_ps(&data_[i]);
        __m256 result = _mm256_mul_ps(val, factor_vec);
        _mm256_store_ps(&data_[i], result);
    }
    for (; i < size_; ++i) {
        data_[i] *= factor;
    }
}

void Tensor::relu_inplace() {
    std::lock_guard<std::mutex> lock(mutex_);
    __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= size_; i += 8) {
        __builtin_prefetch(&data_[i + 64], 0, 3);
        __m256 val = _mm256_load_ps(&data_[i]);
        __m256 result = _mm256_max_ps(val, zero);
        _mm256_store_ps(&data_[i], result);
    }
    for (; i < size_; ++i) {
        data_[i] = std::max(0.0f, data_[i]);
    }
}

void Tensor::softmax_inplace() {
    // Assuming 1D or last dimension
    size_t batch_size = size_ / shape_.back();
    size_t dim = shape_.back();

    for (size_t b = 0; b < batch_size; ++b) {
        float* row = &data_[b * dim];

        // Find max
        float max_val = *std::max_element(row, row + dim);

        // Compute exp and sum
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            row[i] = std::exp(row[i] - max_val);
            sum += row[i];
        }

        // Normalize
        __m256 sum_vec = _mm256_set1_ps(sum);
        size_t i = 0;
        for (; i + 8 <= dim; i += 8) {
            __m256 val = _mm256_load_ps(&row[i]);
            __m256 result = _mm256_div_ps(val, sum_vec);
            _mm256_store_ps(&row[i], result);
        }
        for (; i < dim; ++i) {
            row[i] /= sum;
        }
    }
}



void Tensor::allocate_memory() {
    // Allocate aligned memory for cache optimization (64-byte alignment for AVX-512)
    data_ = static_cast<float*>(std::aligned_alloc(64, size_ * sizeof(float)));
    if (!data_) {
        throw std::bad_alloc();
    }
}