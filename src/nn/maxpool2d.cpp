#include "nn/maxpool2d.hpp"

namespace btd {

MaxPool2D::MaxPool2D(int poolSize, int stride)
    : mPoolSize(poolSize), mStride(stride >= 0 ? stride : poolSize) {
}

Tensor MaxPool2D::forward(const Tensor& input) {
    // Placeholder implementation
    return input;
}

Tensor MaxPool2D::backward(const Tensor& gradOutput) {
    // Placeholder implementation
    return gradOutput;
}

std::string MaxPool2D::getName() const {
    return "MaxPool2D";
}

} // namespace btd
