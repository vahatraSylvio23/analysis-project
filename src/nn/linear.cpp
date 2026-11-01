#include "nn/linear.hpp"

namespace btd {

Linear::Linear(int inFeatures, int outFeatures)
    : mInFeatures(inFeatures), mOutFeatures(outFeatures) {
}

Tensor Linear::forward(const Tensor& input) {
    // Placeholder implementation
    return input;
}

Tensor Linear::backward(const Tensor& gradOutput) {
    // Placeholder implementation
    return gradOutput;
}

std::string Linear::getName() const {
    return "Linear";
}

} // namespace btd
