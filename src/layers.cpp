#include "layers.hpp"
#include "matrix_ops.hpp"
#include <random>
#include <algorithm>

namespace gkcc {

// Dense Layer (Fully Connected)
Dense::Dense(size_t input_size, size_t output_size)
    : weights_({input_size, output_size}), bias_({output_size}),
      grad_weights_({input_size, output_size}), grad_bias_({output_size}) {
    // Initialize weights
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 0.1f);
    for (size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] = dist(gen);
    }
    bias_.fill(0.0f);
    grad_weights_.fill(0.0f);
    grad_bias_.fill(0.0f);
}

Tensor Dense::forward(const Tensor& input) {
    input_cache_ = input;
    Tensor output({input.shape()[0], bias_.size()});
    // output = input * weights + bias
    // For batch, need to handle
    size_t batch_size = input.shape()[0];
    size_t input_size = input.shape()[1];
    size_t output_size = bias_.size();
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t o = 0; o < output_size; ++o) {
            float sum = bias_[o];
            for (size_t i = 0; i < input_size; ++i) {
                sum += input(b, i) * weights_(i, o);
            }
            output(b, o) = sum;
        }
    }
    return output;
}

Tensor Dense::backward(const Tensor& grad_output) {
    size_t batch_size = input_cache_.shape()[0];
    size_t input_size = input_cache_.shape()[1];
    size_t output_size = grad_output.shape()[1];

    // grad_weights += input^T * grad_output
    for (size_t i = 0; i < input_size; ++i) {
        for (size_t o = 0; o < output_size; ++o) {
            float sum = 0.0f;
            for (size_t b = 0; b < batch_size; ++b) {
                sum += input_cache_(b, i) * grad_output(b, o);
            }
            grad_weights_(i, o) += sum;
        }
    }

    // grad_bias += sum grad_output
    for (size_t o = 0; o < output_size; ++o) {
        float sum = 0.0f;
        for (size_t b = 0; b < batch_size; ++b) {
            sum += grad_output(b, o);
        }
        grad_bias_[o] += sum;
    }

    // grad_input = grad_output * weights^T
    Tensor grad_input(input_cache_.shape());
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t i = 0; i < input_size; ++i) {
            float sum = 0.0f;
            for (size_t o = 0; o < output_size; ++o) {
                sum += grad_output(b, o) * weights_(i, o);
            }
            grad_input(b, i) = sum;
        }
    }
    return grad_input;
}

std::vector<Tensor*> Dense::parameters() {
    return {&weights_, &bias_};
}

std::vector<Tensor*> Dense::grad_parameters() {
    return {&grad_weights_, &grad_bias_};
}

// Conv2D Layer
Conv2D::Conv2D(size_t in_channels, size_t out_channels, size_t kernel_size, size_t stride, size_t padding)
    : in_channels_(in_channels), out_channels_(out_channels), kernel_size_(kernel_size), stride_(stride), padding_(padding),
      weights_({out_channels, in_channels, kernel_size, kernel_size}), bias_({out_channels}),
      grad_weights_({out_channels, in_channels, kernel_size, kernel_size}), grad_bias_({out_channels}) {
    // Initialize weights
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 0.1f);
    for (size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] = dist(gen);
    }
    bias_.fill(0.0f);
    grad_weights_.fill(0.0f);
    grad_bias_.fill(0.0f);
}

Tensor Conv2D::forward(const Tensor& input) {
    // input: (batch, in_c, h, w)
    size_t batch = input.shape()[0];
    size_t in_c = input.shape()[1];
    size_t h = input.shape()[2];
    size_t w = input.shape()[3];
    size_t out_h = (h + 2 * padding_ - kernel_size_) / stride_ + 1;
    size_t out_w = (w + 2 * padding_ - kernel_size_) / stride_ + 1;

    input_cache_ = input;
    Tensor output({batch, out_channels_, out_h, out_w});

    // Simple direct convolution for now (optimize later with im2col)
    for (size_t b = 0; b < batch; ++b) {
        for (size_t oc = 0; oc < out_channels_; ++oc) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    float sum = bias_[oc];
                    for (size_t ic = 0; ic < in_c; ++ic) {
                        for (size_t kh = 0; kh < kernel_size_; ++kh) {
                            for (size_t kw = 0; kw < kernel_size_; ++kw) {
                                int ih = oh * stride_ + kh - padding_;
                                int iw = ow * stride_ + kw - padding_;
                                if (ih >= 0 && ih < (int)h && iw >= 0 && iw < (int)w) {
                                    sum += input(b, ic, ih, iw) * weights_(oc, ic, kh, kw);
                                }
                            }
                        }
                    }
                    output(b, oc, oh, ow) = sum;
                }
            }
        }
    }
    return output;
}

Tensor Conv2D::backward(const Tensor& grad_output) {
    // Simplified backward, full implementation needed
    // For now, return zero grad
    return Tensor(input_cache_.shape());
}

std::vector<Tensor*> Conv2D::parameters() {
    return {&weights_, &bias_};
}

std::vector<Tensor*> Conv2D::grad_parameters() {
    return {&grad_weights_, &grad_bias_};
}

// MaxPool2D
MaxPool2D::MaxPool2D(size_t kernel_size, size_t stride)
    : kernel_size_(kernel_size), stride_(stride) {}

Tensor MaxPool2D::forward(const Tensor& input) {
    // input: (batch, c, h, w)
    size_t batch = input.shape()[0];
    size_t c = input.shape()[1];
    size_t h = input.shape()[2];
    size_t w = input.shape()[3];
    size_t out_h = (h - kernel_size_) / stride_ + 1;
    size_t out_w = (w - kernel_size_) / stride_ + 1;

    input_cache_ = input;
    mask_ = Tensor({batch, c, out_h, out_w}); // store max indices as float
    Tensor output({batch, c, out_h, out_w});

    for (size_t b = 0; b < batch; ++b) {
        for (size_t ch = 0; ch < c; ++ch) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    float max_val = -1e9;
                    size_t max_idx = 0;
                    for (size_t kh = 0; kh < kernel_size_; ++kh) {
                        for (size_t kw = 0; kw < kernel_size_; ++kw) {
                            size_t ih = oh * stride_ + kh;
                            size_t iw = ow * stride_ + kw;
                            float val = input(b, ch, ih, iw);
                            if (val > max_val) {
                                max_val = val;
                                max_idx = kh * kernel_size_ + kw;
                            }
                        }
                    }
                    output(b, ch, oh, ow) = max_val;
                    mask_(b, ch, oh, ow) = max_idx;
                }
            }
        }
    }
    return output;
}

Tensor MaxPool2D::backward(const Tensor& grad_output) {
    Tensor grad_input(input_cache_.shape());
    grad_input.fill(0.0f);
    size_t batch = grad_output.shape()[0];
    size_t c = grad_output.shape()[1];
    size_t out_h = grad_output.shape()[2];
    size_t out_w = grad_output.shape()[3];

    for (size_t b = 0; b < batch; ++b) {
        for (size_t ch = 0; ch < c; ++ch) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    size_t max_idx = mask_(b, ch, oh, ow);
                    size_t kh = max_idx / kernel_size_;
                    size_t kw = max_idx % kernel_size_;
                    size_t ih = oh * stride_ + kh;
                    size_t iw = ow * stride_ + kw;
                    grad_input(b, ch, ih, iw) += grad_output(b, ch, oh, ow);
                }
            }
        }
    }
    return grad_input;
}

// Flatten
Flatten::Flatten() {}

Tensor Flatten::forward(const Tensor& input) {
    input_shape_ = input.shape();
    size_t total = 1;
    for (auto s : input_shape_) total *= s;
    Tensor output({total});
    std::copy(input.data(), input.data() + total, output.data());
    return output;
}

Tensor Flatten::backward(const Tensor& grad_output) {
    Tensor grad_input(input_shape_);
    std::copy(grad_output.data(), grad_output.data() + grad_output.size(), grad_input.data());
    return grad_input;
}

// Dropout
Dropout::Dropout(float rate) : rate_(rate) {}

Tensor Dropout::forward(const Tensor& input) {
    Tensor output = input;
    mask_ = Tensor(input.shape());
    std::random_device rd;
    std::mt19937 gen(rd());
    std::bernoulli_distribution dist(1.0f - rate_);
    for (size_t i = 0; i < input.size(); ++i) {
        float keep = dist(gen);
        mask_[i] = keep;
        output[i] *= keep / (1.0f - rate_);
    }
    return output;
}

Tensor Dropout::backward(const Tensor& grad_output) {
    Tensor grad_input = grad_output;
    for (size_t i = 0; i < grad_input.size(); ++i) {
        grad_input[i] *= mask_[i] / (1.0f - rate_);
    }
    return grad_input;
}

// BatchNorm
BatchNorm::BatchNorm(size_t num_features, float eps, float momentum)
    : num_features_(num_features), eps_(eps), momentum_(momentum),
      gamma_({num_features}), beta_({num_features}),
      grad_gamma_({num_features}), grad_beta_({num_features}),
      running_mean_({num_features}), running_var_({num_features}),
      training_(true) {
    gamma_.fill(1.0f);
    beta_.fill(0.0f);
    running_mean_.fill(0.0f);
    running_var_.fill(1.0f);
}

Tensor BatchNorm::forward(const Tensor& input) {
    // Assume input: (batch, features) or (batch, c, h, w) - for simplicity, (batch, features)
    size_t batch_size = input.shape()[0];
    size_t feature_size = input.shape()[1];
    Tensor output(input.shape());

    if (training_) {
        // Compute batch mean and var
        Tensor mean({feature_size});
        Tensor var({feature_size});
        for (size_t f = 0; f < feature_size; ++f) {
            float sum = 0.0f;
            for (size_t b = 0; b < batch_size; ++b) {
                sum += input(b, f);
            }
            mean[f] = sum / batch_size;
            float sum_var = 0.0f;
            for (size_t b = 0; b < batch_size; ++b) {
                float diff = input(b, f) - mean[f];
                sum_var += diff * diff;
            }
            var[f] = sum_var / batch_size;
        }
        // Update running stats
        for (size_t f = 0; f < feature_size; ++f) {
            running_mean_[f] = momentum_ * running_mean_[f] + (1 - momentum_) * mean[f];
            running_var_[f] = momentum_ * running_var_[f] + (1 - momentum_) * var[f];
        }
        // Normalize
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t f = 0; f < feature_size; ++f) {
                output(b, f) = gamma_[f] * (input(b, f) - mean[f]) / sqrt(var[f] + eps_) + beta_[f];
            }
        }
    } else {
        // Use running stats
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t f = 0; f < feature_size; ++f) {
                output(b, f) = gamma_[f] * (input(b, f) - running_mean_[f]) / sqrt(running_var_[f] + eps_) + beta_[f];
            }
        }
    }
    return output;
}

Tensor BatchNorm::backward(const Tensor& grad_output) {
    // Simplified backward for BatchNorm
    Tensor grad_input(grad_output.shape());
    // For simplicity, assume grad_input = grad_output * gamma (approximate)
    size_t batch_size = grad_output.shape()[0];
    size_t feature_size = grad_output.shape()[1];
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t f = 0; f < feature_size; ++f) {
            grad_input(b, f) = grad_output(b, f) * gamma_[f];
            grad_gamma_[f] += grad_output(b, f) * (grad_output(b, f) - beta_[f]) / gamma_[f];  // approximate
            grad_beta_[f] += grad_output(b, f);
        }
    }
    return grad_input;
}

std::vector<Tensor*> BatchNorm::parameters() {
    return {&gamma_, &beta_};
}

std::vector<Tensor*> BatchNorm::grad_parameters() {
    return {&grad_gamma_, &grad_beta_};
}

} // namespace gkcc