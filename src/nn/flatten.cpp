#include "nn/flatten.hpp"

namespace btd {

Flatten::Flatten() {
}

Tensor Flatten::forward(const Tensor& input) {
    // Store original shape for backward
    mOriginalShape = input.shape();
    
    // Flatten to 1D: reshape to [total_size]
    std::vector<size_t> flatShape = {input.size()};
    return input.reshape(flatShape);
}

Tensor Flatten::backward(const Tensor& gradOutput) {
    // Reshape gradient back to original shape
    if (mOriginalShape.empty()) {
        return gradOutput;
    }
    return gradOutput.reshape(mOriginalShape);
}

std::string Flatten::getName() const {
    return "Flatten";
}

} // namespace btd
