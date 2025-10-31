#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <cstddef>
#include <mutex>

class Tensor {
public:
    Tensor() : data_(nullptr), size_(0) {}
    Tensor(const std::vector<size_t>& shape);
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    // 2D access
    float& operator()(size_t i, size_t j);
    const float& operator()(size_t i, size_t j) const;

    // 3D access
    float& operator()(size_t i, size_t j, size_t k);
    const float& operator()(size_t i, size_t j, size_t k) const;

    // 4D access
    float& operator()(size_t i, size_t j, size_t k, size_t l);
    const float& operator()(size_t i, size_t j, size_t k, size_t l) const;

    // General access
    float& operator()(const std::vector<size_t>& indices);
    const float& operator()(const std::vector<size_t>& indices) const;

    // 1D access
    float& operator[](size_t index);
    const float& operator[](size_t index) const;

    size_t ndim() const { return shape_.size(); }
    const std::vector<size_t>& shape() const { return shape_; }
    size_t size() const;

    // Cache-optimized operations
    void fill(float value);
    void copy_from(const Tensor& other);
    void add(const Tensor& other);
    void multiply(const Tensor& other);
    void scale(float factor);

    // In-place operations
    void add_inplace(const Tensor& other);
    void multiply_inplace(const Tensor& other);
    void scale_inplace(float factor);
    void relu_inplace();
    void softmax_inplace();

    // Convenience for 2D
    size_t rows() const { return shape_[0]; }
    size_t cols() const { return shape_[1]; }

    float* data() { return data_; }
    const float* data() const { return data_; }

private:
    std::vector<size_t> shape_;
    size_t size_;
    float* data_;
    mutable std::mutex mutex_; // For thread-safety

    void allocate_memory();
};

#endif