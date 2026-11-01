#include "nn/softmax.hpp"

namespace btd {

Softmax::Softmax() {
}

Tensor Softmax::forward(const Tensor& input) {
    // Placeholder implementation
    return input;
}

Tensor Softmax::backward(const Tensor& gradOutput) {
    // Placeholder implementation
    return gradOutput;
}

std::string Softmax::getName() const {
    return "Softmax";
}

} // namespace btd
