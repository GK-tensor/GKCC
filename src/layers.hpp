#ifndef LAYERS_HPP
#define LAYERS_HPP

#include "tensor.hpp"
#include <vector>
#include <memory>

namespace gkcc {

class Layer {
public:
    virtual ~Layer() = default;
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& grad_output) = 0;
    virtual std::vector<Tensor*> parameters() { return {}; }
    virtual std::vector<Tensor*> grad_parameters() { return {}; }
};

class Dense : public Layer {
public:
    Dense(size_t input_size, size_t output_size);
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;
    std::vector<Tensor*> parameters() override;
    std::vector<Tensor*> grad_parameters() override;

private:
    Tensor weights_;
    Tensor bias_;
    Tensor grad_weights_;
    Tensor grad_bias_;
    Tensor input_cache_;
};

class Conv2D : public Layer {
public:
    Conv2D(size_t in_channels, size_t out_channels, size_t kernel_size, size_t stride = 1, size_t padding = 0);
    Tensor forward(const Tensor& input) override; // input: (batch, in_c, h, w)
    Tensor backward(const Tensor& grad_output) override;
    std::vector<Tensor*> parameters() override;
    std::vector<Tensor*> grad_parameters() override;

private:
    size_t in_channels_, out_channels_, kernel_size_, stride_, padding_;
    Tensor weights_; // (out_c, in_c, k, k)
    Tensor bias_; // (out_c)
    Tensor grad_weights_;
    Tensor grad_bias_;
    Tensor input_cache_;
    Tensor col_cache_;
};

class MaxPool2D : public Layer {
public:
    MaxPool2D(size_t kernel_size, size_t stride = 2);
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;

private:
    size_t kernel_size_, stride_;
    Tensor input_cache_;
    Tensor mask_;
};

class Flatten : public Layer {
public:
    Flatten();
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;

private:
    std::vector<size_t> input_shape_;
};

class Dropout : public Layer {
public:
    Dropout(float rate);
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;

private:
    float rate_;
    Tensor mask_;
};

class BatchNorm : public Layer {
public:
    BatchNorm(size_t num_features, float eps = 1e-5, float momentum = 0.1);
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& grad_output) override;
    std::vector<Tensor*> parameters() override;
    std::vector<Tensor*> grad_parameters() override;

private:
    size_t num_features_;
    float eps_, momentum_;
    Tensor gamma_, beta_;
    Tensor grad_gamma_, grad_beta_;
    Tensor running_mean_, running_var_;
    bool training_;
};

} // namespace gkcc

#endif