#include "nn/flatten.hpp"

namespace btd {

Flatten::Flatten() {
}

Tensor Flatten::forward(const Tensor& input) {
    // Placeholder implementation
    return input;
}

Tensor Flatten::backward(const Tensor& gradOutput) {
    // Placeholder implementation
    return gradOutput;
}

std::string Flatten::getName() const {
    return "Flatten";
}

} // namespace btd
