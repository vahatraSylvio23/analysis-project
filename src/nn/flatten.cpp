#include "nn/flatten.hpp"

namespace btd {

Flatten::Flatten() {
}

Tensor Flatten::forward(const Tensor& input) {
    mOriginalShape.clear();
    mOutputShape.clear();
    if (input.size() == 0) {
        throw std::invalid_argument("Flatten expects a non-empty tensor");
    }

    mOriginalShape = input.shape();

    if (input.ndim() <= 1) {
        mOutputShape = {input.size()};
        return input.reshape(mOutputShape);
    }

    const size_t batchSize = input.shape().front();
    mOutputShape = {batchSize, input.size() / batchSize};
    return input.reshape(mOutputShape);
}

Tensor Flatten::backward(const Tensor& gradOutput) {
    if (mOriginalShape.empty()) {
        throw std::logic_error("Flatten backward called before forward");
    }

    if (gradOutput.shape() != mOutputShape) {
        throw std::invalid_argument("Flatten backward gradient shape does not match forward output");
    }

    return gradOutput.reshape(mOriginalShape);
}

std::string Flatten::getName() const {
    return "Flatten";
}

} // namespace btd
