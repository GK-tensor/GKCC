#include "optimizers.hpp"
#include <cmath>

void SGD::step(Tensor& param, const Tensor& grad) {
    for (size_t i = 0; i < param.size(); ++i) {
        param.data()[i] -= lr_ * grad.data()[i];
    }
}

AdamW::AdamW(float lr, float beta1, float beta2, float eps, float weight_decay)
    : lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay), t_(0) {}

void AdamW::step(Tensor& param, const Tensor& grad) {
    if (m_.size() != param.size()) {
        m_ = Tensor(param.shape());
        v_ = Tensor(param.shape());
        m_.fill(0.0f);
        v_.fill(0.0f);
    }
    t_++;
    float lr_t = lr_ * sqrt(1 - pow(beta2_, t_)) / (1 - pow(beta1_, t_));
    for (size_t i = 0; i < param.size(); ++i) {
        m_.data()[i] = beta1_ * m_.data()[i] + (1 - beta1_) * grad.data()[i];
        v_.data()[i] = beta2_ * v_.data()[i] + (1 - beta2_) * grad.data()[i] * grad.data()[i];
        param.data()[i] -= lr_t * m_.data()[i] / (sqrt(v_.data()[i]) + eps_) + weight_decay_ * param.data()[i];
    }
}

RMSProp::RMSProp(float lr, float alpha, float eps)
    : lr_(lr), alpha_(alpha), eps_(eps) {}

void RMSProp::step(Tensor& param, const Tensor& grad) {
    if (v_.size() != param.size()) {
        v_ = Tensor(param.shape());
        v_.fill(0.0f);
    }
    for (size_t i = 0; i < param.size(); ++i) {
        v_.data()[i] = alpha_ * v_.data()[i] + (1 - alpha_) * grad.data()[i] * grad.data()[i];
        param.data()[i] -= lr_ * grad.data()[i] / (sqrt(v_.data()[i]) + eps_);
    }
}

Adam::Adam(float lr, float beta1, float beta2, float eps)
    : lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), t_(0) {}

void Adam::step(Tensor& param, const Tensor& grad) {
    if (m_.size() != param.size()) {
        m_ = Tensor(param.shape());
        v_ = Tensor(param.shape());
        m_.fill(0.0f);
        v_.fill(0.0f);
    }
    t_++;
    for (size_t i = 0; i < param.size(); ++i) {
        m_.data()[i] = beta1_ * m_.data()[i] + (1 - beta1_) * grad.data()[i];
        v_.data()[i] = beta2_ * v_.data()[i] + (1 - beta2_) * grad.data()[i] * grad.data()[i];
        float m_hat = m_.data()[i] / (1 - pow(beta1_, t_));
        float v_hat = v_.data()[i] / (1 - pow(beta2_, t_));
        param.data()[i] -= lr_ * m_hat / (sqrt(v_hat) + eps_);
    }
}

AdaGrad::AdaGrad(float lr, float eps)
    : lr_(lr), eps_(eps) {}

void AdaGrad::step(Tensor& param, const Tensor& grad) {
    if (accum_.size() != param.size()) {
        accum_ = Tensor(param.shape());
        accum_.fill(0.0f);
    }
    for (size_t i = 0; i < param.size(); ++i) {
        accum_.data()[i] += grad.data()[i] * grad.data()[i];
        param.data()[i] -= lr_ * grad.data()[i] / (sqrt(accum_.data()[i]) + eps_);
    }
}