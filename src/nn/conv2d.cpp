#include "nn/conv2d.hpp"

namespace btd {

Conv2D::Conv2D(int inChannels, int outChannels, int kernelSize, int stride)
    : mInChannels(inChannels), mOutChannels(outChannels), 
      mKernelSize(kernelSize), mStride(stride) {
}

Tensor Conv2D::forward(const Tensor& input) {
    // Placeholder implementation
    return input;
}

Tensor Conv2D::backward(const Tensor& gradOutput) {
    // Placeholder implementation
    return gradOutput;
}

std::string Conv2D::getName() const {
    return "Conv2D";
}

} // namespace btd
