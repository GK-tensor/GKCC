#ifndef LOSS_HPP
#define LOSS_HPP

#include "tensor.hpp"

float mse_loss(const Tensor& pred, const Tensor& target);
Tensor mse_backward(const Tensor& pred, const Tensor& target);

#endif