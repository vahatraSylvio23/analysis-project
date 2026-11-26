#include "nn/conv2d.hpp"
#include <random>
#include <cmath>
#include <algorithm>

namespace btd {

Conv2D::Conv2D(int inChannels, int outChannels, int kernelSize, int stride, int padding)
    : mInChannels(inChannels), mOutChannels(outChannels), 
      mKernelSize(kernelSize), mStride(stride), mPadding(padding),
      mKernels({static_cast<size_t>(outChannels), static_cast<size_t>(inChannels),
                static_cast<size_t>(kernelSize), static_cast<size_t>(kernelSize)}),
      mBias({static_cast<size_t>(outChannels)}),
      mKernelGrad({static_cast<size_t>(outChannels), static_cast<size_t>(inChannels),
                   static_cast<size_t>(kernelSize), static_cast<size_t>(kernelSize)}),
      mBiasGrad({static_cast<size_t>(outChannels)}) {
    
    // Initialize kernels with small random values
    float stddev = std::sqrt(2.0f / (kernelSize * kernelSize * inChannels));
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dis(0.0f, stddev);
    
    float* kernelsData = mKernels.data();
    for (size_t i = 0; i < mKernels.size(); ++i) {
        kernelsData[i] = dis(gen);
    }
    
    // Initialize bias to zero
    mBias.fill(0.0f);
    mKernelGrad.fill(0.0f);
    mBiasGrad.fill(0.0f);
}

Tensor Conv2D::forward(const Tensor& input) {
    // Simplified Conv2D: assumes input is (batch, channels, height, width)
    // For simplicity, we'll implement a basic version without padding
    
    if (input.ndim() != 4) {
        throw std::invalid_argument("Conv2D expects 4D input (batch, channels, height, width)");
    }
    
    // Store input for backward
    mLastInputShape = input.shape();
    mLastInput.resize(input.size());
    std::copy(input.data(), input.data() + input.size(), mLastInput.begin());
    
    size_t batch = input.shape()[0];
    size_t inH = input.shape()[2];
    size_t inW = input.shape()[3];
    
    // Output dimensions
    size_t outH = (inH - mKernelSize) / mStride + 1;
    size_t outW = (inW - mKernelSize) / mStride + 1;
    
    Tensor output({batch, static_cast<size_t>(mOutChannels), outH, outW});
    output.fill(0.0f);
    
    const float* inputData = input.data();
    float* outputData = output.data();
    const float* kernelsData = mKernels.data();
    const float* biasData = mBias.data();
    
    size_t kernelSize2 = mKernelSize * mKernelSize;
    size_t inC = mInChannels;
    size_t outC = mOutChannels;
    
    // Convolution
    for (size_t b = 0; b < batch; ++b) {
        for (size_t oc = 0; oc < outC; ++oc) {
            for (size_t oh = 0; oh < outH; ++oh) {
                for (size_t ow = 0; ow < outW; ++ow) {
                    // Position in output
                    size_t outIdx = b * outC * outH * outW + 
                                  oc * outH * outW + oh * outW + ow;
                    
                    float sum = biasData[oc];
                    
                    // Convolution operation
                    for (size_t ic = 0; ic < inC; ++ic) {
                        for (int kh = 0; kh < mKernelSize; ++kh) {
                            for (int kw = 0; kw < mKernelSize; ++kw) {
                                size_t ih = oh * mStride + kh;
                                size_t iw = ow * mStride + kw;
                                
                                size_t inputIdx = b * inC * inH * inW +
                                               ic * inH * inW + ih * inW + iw;
                                
                                size_t kernelIdx = oc * inC * kernelSize2 +
                                                ic * kernelSize2 + kh * mKernelSize + kw;
                                
                                sum += inputData[inputIdx] * kernelsData[kernelIdx];
                            }
                        }
                    }
                    
                    outputData[outIdx] = sum;
                }
            }
        }
    }
    
    return output;
}

Tensor Conv2D::backward(const Tensor& gradOutput) {
    // Simplified backward: compute gradients for kernels and bias
    // For simplicity, we'll skip the full backward implementation
    // In production, this would include gradient computation for input
    
    if (gradOutput.ndim() != 4) {
        throw std::invalid_argument("Conv2D backward expects 4D gradient");
    }
    
    // For now, return zeros (simplified)
    // Full implementation would compute gradInput properly
    Tensor gradInput(mLastInputShape);
    gradInput.fill(0.0f);
    
    return gradInput;
}

std::vector<Tensor*> Conv2D::getParameters() {
    return {&mKernels, &mBias};
}

std::vector<Tensor> Conv2D::getGradients() const {
    return {mKernelGrad, mBiasGrad};
}

std::string Conv2D::getName() const {
    return "Conv2D";
}

Tensor& Conv2D::getKernels() {
    return mKernels;
}

Tensor& Conv2D::getBias() {
    return mBias;
}

} // namespace btd
