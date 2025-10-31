#include "models.hpp"
#include "matrix_ops.hpp"
#include <cmath>
#include <fstream>

Linear::Linear(size_t in, size_t out) : weights_({in, out}), bias_({1, out}), grad_weights_({in, out}), grad_bias_({1, out}) {
    // Initialize weights randomly, bias to 0.0
    ::srand(42);
    for (size_t i = 0; i < weights_.size(); ++i) {
        weights_.data()[i] = (::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
    }
    std::fill(bias_.data(), bias_.data() + bias_.size(), 0.0f);
}

Tensor Linear::forward(const Tensor& input) {
    // Assume input shape (batch_size, in_features)
    Tensor output({input.shape()[0], weights_.shape()[1]});
    // Fused GEMM with bias
    gemm_bias(input, weights_, output, bias_);
    return output;
}

void Linear::backward(const Tensor& input, const Tensor& grad_output) {
    // Compute gradients
    // grad_weights = input^T * grad_output
    for (size_t i = 0; i < weights_.shape()[0]; ++i) {
        for (size_t j = 0; j < weights_.shape()[1]; ++j) {
            float sum = 0.0f;
            for (size_t b = 0; b < input.shape()[0]; ++b) {
                sum += input(b, i) * grad_output(b, j);
            }
            grad_weights_(i, j) = sum;
        }
    }
    // grad_bias = sum over batch of grad_output
    for (size_t j = 0; j < bias_.shape()[1]; ++j) {
        float sum = 0.0f;
        for (size_t b = 0; b < grad_output.shape()[0]; ++b) {
            sum += grad_output(b, j);
        }
        grad_bias_(0, j) = sum;
    }
}

RNN::RNN(size_t in, size_t hid, size_t out) : Wxh_({in, hid}), Whh_({hid, hid}), Why_({hid, out}), bh_({1, hid}), by_({1, out}),
                                               grad_Wxh_({in, hid}), grad_Whh_({hid, hid}), grad_Why_({hid, out}), grad_bh_({1, hid}), grad_by_({1, out}) {
    ::srand(42);
    auto init = [&](Tensor& t) {
        for (size_t i = 0; i < t.size(); ++i) {
            t.data()[i] = (::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
        }
    };
    init(Wxh_); init(Whh_); init(Why_);
    std::fill(bh_.data(), bh_.data() + bh_.size(), 0.0f);
    std::fill(by_.data(), by_.data() + by_.size(), 0.0f);
}

Tensor RNN::forward(const Tensor& input, Tensor& h) {
    // h = tanh(input * Wxh + h * Whh + bh)
    Tensor hx({input.shape()[0], Wxh_.shape()[1]});
    gemm(input, Wxh_, hx);
    Tensor hh({h.shape()[0], Whh_.shape()[1]});
    gemm(h, Whh_, hh);
    for (size_t i = 0; i < h.shape()[0]; ++i) {
        for (size_t j = 0; j < h.shape()[1]; ++j) {
            h(i, j) = std::tanh(hx(i, j) + hh(i, j) + bh_(0, j));
        }
    }
    Tensor output({h.shape()[0], Why_.shape()[1]});
    gemm(h, Why_, output);
    for (size_t i = 0; i < output.shape()[0]; ++i) {
        for (size_t j = 0; j < output.shape()[1]; ++j) {
            output(i, j) += by_(0, j);
        }
    }
    return output;
}

void RNN::backward(const Tensor& input, const Tensor& grad_output, const Tensor& h, const Tensor& prev_h) {
    // Simplified backward, not full BPTT
    // grad_Why = h^T * grad_output
    for (size_t i = 0; i < Why_.shape()[0]; ++i) {
        for (size_t j = 0; j < Why_.shape()[1]; ++j) {
            float sum = 0.0f;
            for (size_t b = 0; b < h.shape()[0]; ++b) {
                sum += h(b, i) * grad_output(b, j);
            }
            grad_Why_(i, j) = sum;
        }
    }
    // grad_by = sum grad_output
    for (size_t j = 0; j < by_.shape()[1]; ++j) {
        float sum = 0.0f;
        for (size_t b = 0; b < grad_output.shape()[0]; ++b) {
            sum += grad_output(b, j);
        }
        grad_by_(0, j) = sum;
    }
    // Simplified, not computing others
}

SelfAttention::SelfAttention(size_t d_model) : Wq_({d_model, d_model}), Wk_({d_model, d_model}), Wv_({d_model, d_model}), Wo_({d_model, d_model}), d_model_(d_model) {
    ::srand(42);
    auto init = [&](Tensor& t) {
        for (size_t i = 0; i < t.size(); ++i) {
            t.data()[i] = (::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
        }
    };
    init(Wq_); init(Wk_); init(Wv_); init(Wo_);
}

Tensor SelfAttention::forward(const Tensor& input, size_t seq_len) {
    // input (seq_len, d_model)
    Tensor Q({seq_len, d_model_});
    gemm(input, Wq_, Q);
    Tensor K({seq_len, d_model_});
    gemm(input, Wk_, K);
    Tensor V({seq_len, d_model_});
    gemm(input, Wv_, V);

    Tensor K_T = transpose(K);
    Tensor scores({seq_len, seq_len});
    gemm(Q, K_T, scores);

    float scale = 1.0f / std::sqrt(d_model_);
    for (size_t i = 0; i < scores.size(); ++i) {
        scores.data()[i] *= scale;
    }

    Tensor attn_probs = softmax(scores);
    Tensor attn({seq_len, d_model_});
    gemm(attn_probs, V, attn);

    Tensor output({seq_len, d_model_});
    gemm(attn, Wo_, output);
    return output;
}

// MultiHeadAttention
MultiHeadAttention::MultiHeadAttention(size_t d_model, size_t num_heads)
    : heads_(), Wo_({d_model, d_model}), num_heads_(num_heads), d_model_(d_model) {
    size_t d_head = d_model / num_heads;
    for (size_t i = 0; i < num_heads; ++i) {
        heads_.emplace_back(d_head);
    }
    // Initialize Wo_
    ::srand(42);
    for (size_t i = 0; i < Wo_.size(); ++i) {
        Wo_[i] = (::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
    }
}

Tensor MultiHeadAttention::forward(const Tensor& input, size_t seq_len) {
    size_t batch = input.shape()[0];
    size_t d_head = d_model_ / num_heads_;
    std::vector<Tensor> head_outputs;
    for (auto& head : heads_) {
        head_outputs.push_back(head.forward(input, seq_len));
    }
    // Concatenate heads
    Tensor concat({seq_len, d_model_});
    for (size_t h = 0; h < num_heads_; ++h) {
        for (size_t s = 0; s < seq_len; ++s) {
            for (size_t d = 0; d < d_head; ++d) {
                concat(s, h * d_head + d) = head_outputs[h](s, d);
            }
        }
    }
    // Apply Wo_
    Tensor output({seq_len, d_model_});
    gemm(concat, Wo_, output);
    return output;
}

// PositionalEncoding
PositionalEncoding::PositionalEncoding(size_t d_model, size_t max_len)
    : pe_({max_len, d_model}), d_model_(d_model), max_len_(max_len) {
    for (size_t pos = 0; pos < max_len; ++pos) {
        for (size_t i = 0; i < d_model; ++i) {
            float angle = pos / pow(10000, (float)(2 * i) / d_model);
            pe_(pos, i) = (i % 2 == 0) ? sin(angle) : cos(angle);
        }
    }
}

Tensor PositionalEncoding::forward(const Tensor& input) {
    Tensor output = input;
    size_t seq_len = input.shape()[0];
    for (size_t s = 0; s < seq_len; ++s) {
        for (size_t d = 0; d < d_model_; ++d) {
            output(s, d) += pe_(s, d);
        }
    }
    return output;
}

// FeedForward
FeedForward::FeedForward(size_t d_model, size_t d_ff)
    : fc1_{d_model, d_ff}, fc2_{d_ff, d_model} {}

Tensor FeedForward::forward(const Tensor& input) {
    Tensor hidden = fc1_.forward(input);
    hidden.relu_inplace();
    return fc2_.forward(hidden);
}

// EncoderLayer
EncoderLayer::EncoderLayer(size_t d_model, size_t num_heads, size_t d_ff)
    : self_attn_(d_model, num_heads), ff_(d_model, d_ff), norm1_({d_model}), norm2_({d_model}), d_model_(d_model) {
    norm1_.fill(1.0f);
    norm2_.fill(1.0f);
}

Tensor EncoderLayer::forward(const Tensor& input, size_t seq_len) {
    Tensor attn_out = self_attn_.forward(input, seq_len);
    Tensor add1 = input;
    for (size_t i = 0; i < add1.size(); ++i) add1[i] += attn_out[i];
    // Layer norm (simplified)
    Tensor norm_out1 = add1;
    for (size_t d = 0; d < d_model_; ++d) {
        float mean = 0.0f;
        for (size_t s = 0; s < seq_len; ++s) mean += norm_out1(s, d);
        mean /= seq_len;
        for (size_t s = 0; s < seq_len; ++s) norm_out1(s, d) -= mean;
    }

    Tensor ff_out = ff_.forward(norm_out1);
    Tensor add2 = norm_out1;
    for (size_t i = 0; i < add2.size(); ++i) add2[i] += ff_out[i];
    // Layer norm
    Tensor output = add2;
    for (size_t d = 0; d < d_model_; ++d) {
        float mean = 0.0f;
        for (size_t s = 0; s < seq_len; ++s) mean += output(s, d);
        mean /= seq_len;
        for (size_t s = 0; s < seq_len; ++s) output(s, d) -= mean;
    }
    return output;
}

// DecoderLayer
DecoderLayer::DecoderLayer(size_t d_model, size_t num_heads, size_t d_ff)
    : self_attn_(d_model, num_heads), cross_attn_(d_model, num_heads), ff_(d_model, d_ff),
      norm1_({d_model}), norm2_({d_model}), norm3_({d_model}), d_model_(d_model) {
    norm1_.fill(1.0f);
    norm2_.fill(1.0f);
    norm3_.fill(1.0f);
}

Tensor DecoderLayer::forward(const Tensor& input, const Tensor& enc_output, size_t seq_len) {
    Tensor self_attn_out = self_attn_.forward(input, seq_len);
    Tensor add1 = input;
    for (size_t i = 0; i < add1.size(); ++i) add1[i] += self_attn_out[i];
    Tensor norm_out1 = add1; // simplified norm

    Tensor cross_attn_out = cross_attn_.forward(norm_out1, seq_len); // simplified
    Tensor add2 = norm_out1;
    for (size_t i = 0; i < add2.size(); ++i) add2[i] += cross_attn_out[i];
    Tensor norm_out2 = add2;

    Tensor ff_out = ff_.forward(norm_out2);
    Tensor add3 = norm_out2;
    for (size_t i = 0; i < add3.size(); ++i) add3[i] += ff_out[i];
    Tensor output = add3; // simplified norm
    return output;
}

// TransformerEncoder
TransformerEncoder::TransformerEncoder(size_t num_layers, size_t d_model, size_t num_heads, size_t d_ff)
    : pe_(d_model), layers_() {
    for (size_t i = 0; i < num_layers; ++i) {
        layers_.emplace_back(d_model, num_heads, d_ff);
    }
}

Tensor TransformerEncoder::forward(const Tensor& input, size_t seq_len) {
    Tensor x = pe_.forward(input);
    for (auto& layer : layers_) {
        x = layer.forward(x, seq_len);
    }
    return x;
}

// TransformerDecoder
TransformerDecoder::TransformerDecoder(size_t num_layers, size_t d_model, size_t num_heads, size_t d_ff)
    : pe_(d_model), layers_() {
    for (size_t i = 0; i < num_layers; ++i) {
        layers_.emplace_back(d_model, num_heads, d_ff);
    }
}

Tensor TransformerDecoder::forward(const Tensor& input, const Tensor& enc_output, size_t seq_len) {
    Tensor x = pe_.forward(input);
    for (auto& layer : layers_) {
        x = layer.forward(x, enc_output, seq_len);
    }
    return x;
}

// CNN
void CNN::add_layer(std::unique_ptr<gkcc::Layer> layer) {
    layers_.push_back(std::move(layer));
}

Tensor CNN::forward(const Tensor& input) {
    Tensor current = input;
    for (auto& layer : layers_) {
        current = layer->forward(current);
    }
    return current;
}

Tensor CNN::backward(const Tensor& grad_output) {
    Tensor current_grad = grad_output;
    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) {
        current_grad = (*it)->backward(current_grad);
    }
    return current_grad;
}

std::vector<Tensor*> CNN::parameters() {
    std::vector<Tensor*> params;
    for (auto& layer : layers_) {
        auto layer_params = layer->parameters();
        params.insert(params.end(), layer_params.begin(), layer_params.end());
    }
    return params;
}

std::vector<Tensor*> CNN::grad_parameters() {
    std::vector<Tensor*> grad_params;
    for (auto& layer : layers_) {
        auto layer_grad_params = layer->grad_parameters();
        grad_params.insert(grad_params.end(), layer_grad_params.begin(), layer_grad_params.end());
    }
    return grad_params;
}

void CNN::save(const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    auto params = parameters();
    size_t num_params = params.size();
    file.write(reinterpret_cast<char*>(&num_params), sizeof(num_params));
    for (auto* param : params) {
        size_t size = param->size();
        file.write(reinterpret_cast<char*>(&size), sizeof(size));
        file.write(reinterpret_cast<char*>(param->data()), size * sizeof(float));
    }
}

void CNN::load(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    auto params = parameters();
    size_t num_params;
    file.read(reinterpret_cast<char*>(&num_params), sizeof(num_params));
    for (size_t i = 0; i < num_params; ++i) {
        size_t size;
        file.read(reinterpret_cast<char*>(&size), sizeof(size));
        file.read(reinterpret_cast<char*>(params[i]->data()), size * sizeof(float));
    }
}

// Generator
Generator::Generator() {
    // Simple generator: Dense layers
    add_layer(std::make_unique<gkcc::Dense>(100, 256));
    add_layer(std::make_unique<gkcc::Dense>(256, 512));
    add_layer(std::make_unique<gkcc::Dense>(512, 784)); // For MNIST-like
}

// Discriminator
Discriminator::Discriminator() {
    // Simple discriminator: Conv layers + Dense
    add_layer(std::make_unique<gkcc::Conv2D>(1, 32, 3, 1, 1));
    add_layer(std::make_unique<gkcc::MaxPool2D>(2));
    add_layer(std::make_unique<gkcc::Conv2D>(32, 64, 3, 1, 1));
    add_layer(std::make_unique<gkcc::MaxPool2D>(2));
    add_layer(std::make_unique<gkcc::Flatten>());
    add_layer(std::make_unique<gkcc::Dense>(64 * 7 * 7, 128));
    add_layer(std::make_unique<gkcc::Dense>(128, 1));  // Binary output
}

SimpleRNN::SimpleRNN(size_t input_size, size_t hidden_size, size_t output_size)
    : Wxh_({input_size, hidden_size}), Whh_({hidden_size, hidden_size}), Why_({hidden_size, output_size}),
      bh_({1, hidden_size}), by_({1, output_size}),
      grad_Wxh_({input_size, hidden_size}), grad_Whh_({hidden_size, hidden_size}), grad_Why_({hidden_size, output_size}),
      grad_bh_({1, hidden_size}), grad_by_({1, output_size}),
      input_size_(input_size), hidden_size_(hidden_size), output_size_(output_size) {
    // Initialize
    ::srand(42);
    auto init = [&](Tensor& t) {
        for (size_t i = 0; i < t.size(); ++i) {
            t.data()[i] = (::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
        }
    };
    init(Wxh_); init(Whh_); init(Why_);
    bh_.fill(0.0f); by_.fill(0.0f);
}

Tensor SimpleRNN::forward(const Tensor& input, Tensor& h) {
    // input: (seq_len, batch_size, input_size)
    size_t seq_len = input.shape()[0];
    size_t batch_size = input.shape()[1];
    Tensor output({seq_len, batch_size, output_size_});
    h = Tensor({batch_size, hidden_size_});
    h.fill(0.0f);

    for (size_t t = 0; t < seq_len; ++t) {
        Tensor x_t({batch_size, input_size_});
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t i = 0; i < input_size_; ++i) {
                x_t(b, i) = input(t, b, i);
            }
        }
        Tensor h_new({batch_size, hidden_size_});
        gemm_bias(x_t, Wxh_, h_new, bh_);  // x_t * Wxh + bh
        Tensor h_prev = h;
        Tensor temp({batch_size, hidden_size_});
        gemm(h_prev, Whh_, temp);  // h * Whh
        for (size_t i = 0; i < h_new.size(); ++i) {
            h_new.data()[i] += temp.data()[i];
        }
        // Tanh
        for (size_t i = 0; i < h_new.size(); ++i) {
            h_new.data()[i] = tanh(h_new.data()[i]);
        }
        h = h_new;
        Tensor y_t({batch_size, output_size_});
        gemm_bias(h, Why_, y_t, by_);
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t o = 0; o < output_size_; ++o) {
                output(t, b, o) = y_t(b, o);
            }
        }
    }
    return output;
}

void SimpleRNN::backward(const Tensor& input, const Tensor& grad_output, Tensor& h) {
    // Simplified
}

LSTM::LSTM(size_t input_size, size_t hidden_size)
    : Wf_({input_size, hidden_size}), Wi_({input_size, hidden_size}), Wo_({input_size, hidden_size}), Wc_({input_size, hidden_size}),
      Uf_({hidden_size, hidden_size}), Ui_({hidden_size, hidden_size}), Uo_({hidden_size, hidden_size}), Uc_({hidden_size, hidden_size}),
      bf_({1, hidden_size}), bi_({1, hidden_size}), bo_({1, hidden_size}), bc_({1, hidden_size}),
      grad_Wf_({input_size, hidden_size}), grad_Wi_({input_size, hidden_size}), grad_Wo_({input_size, hidden_size}), grad_Wc_({input_size, hidden_size}),
      grad_Uf_({hidden_size, hidden_size}), grad_Ui_({hidden_size, hidden_size}), grad_Uo_({hidden_size, hidden_size}), grad_Uc_({hidden_size, hidden_size}),
      grad_bf_({1, hidden_size}), grad_bi_({1, hidden_size}), grad_bo_({1, hidden_size}), grad_bc_({1, hidden_size}),
      input_size_(input_size), hidden_size_(hidden_size) {
    // Initialize weights
    ::srand(42);
    auto init = [&](Tensor& t) {
        for (size_t i = 0; i < t.size(); ++i) {
            t.data()[i] = (::rand() / (float)RAND_MAX - 0.5f) * 0.1f;
        }
    };
    init(Wf_); init(Wi_); init(Wo_); init(Wc_);
    init(Uf_); init(Ui_); init(Uo_); init(Uc_);
    bf_.fill(0.0f); bi_.fill(0.0f); bo_.fill(0.0f); bc_.fill(0.0f);
}

Tensor LSTM::forward(const Tensor& input, Tensor& h, Tensor& c) {
    // input: (seq_len, batch_size, input_size)
    size_t seq_len = input.shape()[0];
    size_t batch_size = input.shape()[1];
    Tensor output({seq_len, batch_size, hidden_size_});
    h = Tensor({batch_size, hidden_size_});
    c = Tensor({batch_size, hidden_size_});
    h.fill(0.0f);
    c.fill(0.0f);

    for (size_t t = 0; t < seq_len; ++t) {
        Tensor x_t({batch_size, input_size_});
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t i = 0; i < input_size_; ++i) {
                x_t(b, i) = input(t, b, i);
            }
        }
        // Forget gate
        Tensor f_t({batch_size, hidden_size_});
        gemm_bias(x_t, Wf_, f_t, bf_);
        Tensor temp_f({batch_size, hidden_size_});
        gemm(h, Uf_, temp_f);
        for (size_t i = 0; i < f_t.size(); ++i) f_t.data()[i] += temp_f.data()[i];
        sigmoid_inplace(f_t);
        // Input gate
        Tensor i_t({batch_size, hidden_size_});
        gemm_bias(x_t, Wi_, i_t, bi_);
        Tensor temp_i({batch_size, hidden_size_});
        gemm(h, Ui_, temp_i);
        for (size_t i = 0; i < i_t.size(); ++i) i_t.data()[i] += temp_i.data()[i];
        sigmoid_inplace(i_t);
        // Candidate
        Tensor c_tilde({batch_size, hidden_size_});
        gemm_bias(x_t, Wc_, c_tilde, bc_);
        Tensor temp_c({batch_size, hidden_size_});
        gemm(h, Uc_, temp_c);
        for (size_t i = 0; i < c_tilde.size(); ++i) c_tilde.data()[i] += temp_c.data()[i];
        tanh_inplace(c_tilde);
        // Cell
        Tensor c_new({batch_size, hidden_size_});
        for (size_t i = 0; i < c.size(); ++i) {
            c_new.data()[i] = f_t.data()[i] * c.data()[i] + i_t.data()[i] * c_tilde.data()[i];
        }
        c = c_new;
        // Output gate
        Tensor o_t({batch_size, hidden_size_});
        gemm_bias(x_t, Wo_, o_t, bo_);
        Tensor temp_o({batch_size, hidden_size_});
        gemm(h, Uo_, temp_o);
        for (size_t i = 0; i < o_t.size(); ++i) o_t.data()[i] += temp_o.data()[i];
        sigmoid_inplace(o_t);
        // Hidden
        Tensor h_new({batch_size, hidden_size_});
        for (size_t i = 0; i < h.size(); ++i) {
            h_new.data()[i] = o_t.data()[i] * std::tanh(c.data()[i]);
        }
        h = h_new;
        // Output
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t hd = 0; hd < hidden_size_; ++hd) {
                output(t, b, hd) = h(b, hd);
            }
        }
    }
    return output;
}

void LSTM::backward(const Tensor& input, const Tensor& grad_output, Tensor& h, Tensor& c) {
    // Simplified backward - full BPTT would be complex
    // For now, approximate
    // Gradients for weights would need accumulation over time
    // Skipping for brevity
}