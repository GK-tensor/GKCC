#ifndef MODELS_HPP
#define MODELS_HPP

#include "tensor.hpp"
#include "layers.hpp"
#include <memory>

class Linear {
    Tensor weights_;
    Tensor bias_;
    Tensor grad_weights_;
    Tensor grad_bias_;
public:
    Linear(size_t in_features, size_t out_features);
    Tensor forward(const Tensor& input);
    void backward(const Tensor& input, const Tensor& grad_output);
    Tensor& weights() { return weights_; }
    Tensor& bias() { return bias_; }
    Tensor& grad_weights() { return grad_weights_; }
    Tensor& grad_bias() { return grad_bias_; }
};

class RNN {
    Tensor Wxh_, Whh_, Why_, bh_, by_;
    Tensor grad_Wxh_, grad_Whh_, grad_Why_, grad_bh_, grad_by_;
public:
    RNN(size_t input_size, size_t hidden_size, size_t output_size);
    Tensor forward(const Tensor& input, Tensor& h);
    void backward(const Tensor& input, const Tensor& grad_output, const Tensor& h, const Tensor& prev_h);
    // Gradients access
    Tensor& Wxh() { return Wxh_; }
    Tensor& grad_Wxh() { return grad_Wxh_; }
    // etc.
};

class SelfAttention {
    Tensor Wq_, Wk_, Wv_, Wo_;
    size_t d_model_;
public:
    SelfAttention(size_t d_model);
    Tensor forward(const Tensor& input, size_t seq_len);
};

class MultiHeadAttention {
    std::vector<SelfAttention> heads_;
    Tensor Wo_;
    size_t num_heads_, d_model_;
public:
    MultiHeadAttention(size_t d_model, size_t num_heads);
    Tensor forward(const Tensor& input, size_t seq_len);
};

class PositionalEncoding {
    Tensor pe_;
    size_t d_model_, max_len_;
public:
    PositionalEncoding(size_t d_model, size_t max_len = 5000);
    Tensor forward(const Tensor& input);
};

class FeedForward {
    gkcc::Dense fc1_, fc2_;
public:
    FeedForward(size_t d_model, size_t d_ff);
    Tensor forward(const Tensor& input);
};

class EncoderLayer {
    MultiHeadAttention self_attn_;
    FeedForward ff_;
    Tensor norm1_, norm2_;
    size_t d_model_;
public:
    EncoderLayer(size_t d_model, size_t num_heads, size_t d_ff);
    Tensor forward(const Tensor& input, size_t seq_len);
};

class DecoderLayer {
    MultiHeadAttention self_attn_, cross_attn_;
    FeedForward ff_;
    Tensor norm1_, norm2_, norm3_;
    size_t d_model_;
public:
    DecoderLayer(size_t d_model, size_t num_heads, size_t d_ff);
    Tensor forward(const Tensor& input, const Tensor& enc_output, size_t seq_len);
};

class TransformerEncoder {
    PositionalEncoding pe_;
    std::vector<EncoderLayer> layers_;
public:
    TransformerEncoder(size_t num_layers, size_t d_model, size_t num_heads, size_t d_ff);
    Tensor forward(const Tensor& input, size_t seq_len);
};

class TransformerDecoder {
    PositionalEncoding pe_;
    std::vector<DecoderLayer> layers_;
public:
    TransformerDecoder(size_t num_layers, size_t d_model, size_t num_heads, size_t d_ff);
    Tensor forward(const Tensor& input, const Tensor& enc_output, size_t seq_len);
};

class CNN {
    std::vector<std::unique_ptr<gkcc::Layer>> layers_;
public:
    CNN() = default;
    void add_layer(std::unique_ptr<gkcc::Layer> layer);
    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& grad_output);
    std::vector<Tensor*> parameters();
    std::vector<Tensor*> grad_parameters();
    void save(const std::string& filename);
    void load(const std::string& filename);
};

class Generator : public CNN {
public:
    Generator();
};

class Discriminator : public CNN {
public:
    Discriminator();
};

class SimpleRNN {
    Tensor Wxh_, Whh_, Why_, bh_, by_;
    Tensor grad_Wxh_, grad_Whh_, grad_Why_, grad_bh_, grad_by_;
    size_t input_size_, hidden_size_, output_size_;
public:
    SimpleRNN(size_t input_size, size_t hidden_size, size_t output_size);
    Tensor forward(const Tensor& input, Tensor& h);  // input: (seq_len, batch, input_size)
    void backward(const Tensor& input, const Tensor& grad_output, Tensor& h);
    // Gradients access
    Tensor& Wxh() { return Wxh_; }
    Tensor& grad_Wxh() { return grad_Wxh_; }
    // etc.
};

class LSTM {
    Tensor Wf_, Wi_, Wo_, Wc_;  // Forget, input, output, candidate weights
    Tensor Uf_, Ui_, Uo_, Uc_;  // Recurrent weights
    Tensor bf_, bi_, bo_, bc_;  // Biases
    Tensor grad_Wf_, grad_Wi_, grad_Wo_, grad_Wc_;
    Tensor grad_Uf_, grad_Ui_, grad_Uo_, grad_Uc_;
    Tensor grad_bf_, grad_bi_, grad_bo_, grad_bc_;
    size_t input_size_, hidden_size_;
public:
    LSTM(size_t input_size, size_t hidden_size);
    Tensor forward(const Tensor& input, Tensor& h, Tensor& c);  // input: (seq_len, batch, input_size)
    void backward(const Tensor& input, const Tensor& grad_output, Tensor& h, Tensor& c);
    // Gradients access
    Tensor& Wf() { return Wf_; }
    Tensor& grad_Wf() { return grad_Wf_; }
    // Similarly for others...
};

#endif