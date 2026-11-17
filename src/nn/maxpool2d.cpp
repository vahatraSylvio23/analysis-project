#include "nn/maxpool2d.hpp"
#include <algorithm>
#include <cmath>

namespace btd {

MaxPool2D::MaxPool2D(int poolSize, int stride)
    : mPoolSize(poolSize), mStride(stride >= 0 ? stride : poolSize) {
}

Tensor MaxPool2D::forward(const Tensor& input) {
    // MaxPool2D: assumes input is (batch, channels, height, width)
    
    if (input.ndim() != 4) {
        throw std::invalid_argument("MaxPool2D expects 4D input (batch, channels, height, width)");
    }
    
    // Store input for backward
    mLastInputShape = input.shape();
    mLastInput.resize(input.size());
    std::copy(input.data(), input.data() + input.size(), mLastInput.begin());
    
    size_t batch = input.shape()[0];
    size_t channels = input.shape()[1];
    size_t inH = input.shape()[2];
    size_t inW = input.shape()[3];
    
    // Output dimensions
    size_t outH = (inH - mPoolSize) / mStride + 1;
    size_t outW = (inW - mPoolSize) / mStride + 1;
    
    Tensor output({batch, channels, outH, outW});
    mMaxIndices.resize(batch * channels * outH * outW);
    
    const float* inputData = input.data();
    float* outputData = output.data();
    
    // Max pooling
    for (size_t b = 0; b < batch; ++b) {
        for (size_t c = 0; c < channels; ++c) {
            for (size_t oh = 0; oh < outH; ++oh) {
                for (size_t ow = 0; ow < outW; ++ow) {
                    size_t outIdx = b * channels * outH * outW + 
                                  c * outH * outW + oh * outW + ow;
                    
                    float maxVal = -std::numeric_limits<float>::infinity();
                    int maxIdx = -1;
                    
                    // Find max in pooling window
                    for (int ph = 0; ph < mPoolSize; ++ph) {
                        for (int pw = 0; pw < mPoolSize; ++pw) {
                            size_t ih = oh * mStride + ph;
                            size_t iw = ow * mStride + pw;
                            
                            size_t inputIdx = b * channels * inH * inW +
                                           c * inH * inW + ih * inW + iw;
                            
                            if (inputData[inputIdx] > maxVal) {
                                maxVal = inputData[inputIdx];
                                maxIdx = inputIdx;
                            }
                        }
                    }
                    
                    outputData[outIdx] = maxVal;
                    mMaxIndices[outIdx] = maxIdx;
                }
            }
        }
    }
    
    return output;
}

Tensor MaxPool2D::backward(const Tensor& gradOutput) {
    // Backward: propagate gradient only to max indices
    
    Tensor gradInput(mLastInputShape);
    gradInput.fill(0.0f);
    
    float* gradInputData = gradInput.data();
    const float* gradOutputData = gradOutput.data();
    
    // Propagate gradients
    for (size_t i = 0; i < mMaxIndices.size(); ++i) {
        int maxIdx = mMaxIndices[i];
        if (maxIdx >= 0) {
            gradInputData[maxIdx] += gradOutputData[i];
        }
    }
    
    return gradInput;
}

std::string MaxPool2D::getName() const {
    return "MaxPool2D";
}

} // namespace btd
