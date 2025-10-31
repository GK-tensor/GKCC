#ifndef LOSS_HPP
#define LOSS_HPP

#include "tensor.hpp"

float mse_loss(const Tensor& pred, const Tensor& target);
Tensor mse_backward(const Tensor& pred, const Tensor& target);

float cross_entropy_loss(const Tensor& pred, const Tensor& target);
Tensor cross_entropy_backward(const Tensor& pred, const Tensor& target);

#endif