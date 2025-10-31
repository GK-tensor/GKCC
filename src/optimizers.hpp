#ifndef OPTIMIZERS_HPP
#define OPTIMIZERS_HPP

#include "tensor.hpp"

class SGD {
    float lr_;
public:
    SGD(float learning_rate) : lr_(learning_rate) {}
    void step(Tensor& param, const Tensor& grad);
};

class AdamW {
    float lr_, beta1_, beta2_, eps_, weight_decay_;
    size_t t_;
    Tensor m_, v_;
public:
    AdamW(float lr = 0.001, float beta1 = 0.9, float beta2 = 0.999, float eps = 1e-8, float weight_decay = 0.01);
    void step(Tensor& param, const Tensor& grad);
};

class RMSProp {
    float lr_, alpha_, eps_;
    Tensor v_;
public:
    RMSProp(float lr = 0.01, float alpha = 0.99, float eps = 1e-8);
    void step(Tensor& param, const Tensor& grad);
};

class Adam {
    float lr_, beta1_, beta2_, eps_;
    size_t t_;
    Tensor m_, v_;
public:
    Adam(float lr = 0.001, float beta1 = 0.9, float beta2 = 0.999, float eps = 1e-8);
    void step(Tensor& param, const Tensor& grad);
};

class AdaGrad {
    float lr_, eps_;
    Tensor accum_;
public:
    AdaGrad(float lr = 0.01, float eps = 1e-8);
    void step(Tensor& param, const Tensor& grad);
};

#endif