#include "nn/relu.hpp"

namespace btd {

ReLU::ReLU() {
}

Tensor ReLU::forward(const Tensor& input) {
    // Placeholder implementation
    return input;
}

Tensor ReLU::backward(const Tensor& gradOutput) {
    // Placeholder implementation
    return gradOutput;
}

std::string ReLU::getName() const {
    return "ReLU";
}

} // namespace btd
