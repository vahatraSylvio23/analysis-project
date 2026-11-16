#include "nn/softmax.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace btd {

Softmax::Softmax() {
}

Tensor Softmax::forward(const Tensor& input) {
    // Forward: softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
    // Numerical stability: subtract max before exp
    
    mOutputShape = input.shape();
    mOutput.resize(input.size());
    
    // For 1D or 2D tensors (batch mode)
    if (input.ndim() == 1) {
        // Single sample
        float maxVal = input.max();
        std::copy(input.data(), input.data() + input.size(), mOutput.begin());
        
        // exp(x - max)
        float sum = 0.0f;
        for (size_t i = 0; i < input.size(); ++i) {
            mOutput[i] = std::exp(mOutput[i] - maxVal);
            sum += mOutput[i];
        }
        
        // Normalize
        for (size_t i = 0; i < input.size(); ++i) {
            mOutput[i] /= sum;
        }
    } else if (input.ndim() == 2) {
        // Batch mode: (batch_size, classes)
        size_t batchSize = input.shape()[0];
        size_t numClasses = input.shape()[1];
        
        const float* inputData = input.data();
        
        for (size_t b = 0; b < batchSize; ++b) {
            // Find max for this sample
            float maxVal = inputData[b * numClasses];
            for (size_t c = 0; c < numClasses; ++c) {
                maxVal = std::max(maxVal, inputData[b * numClasses + c]);
            }
            
            // exp(x - max) and sum
            float sum = 0.0f;
            for (size_t c = 0; c < numClasses; ++c) {
                mOutput[b * numClasses + c] = 
                    std::exp(inputData[b * numClasses + c] - maxVal);
                sum += mOutput[b * numClasses + c];
            }
            
            // Normalize
            for (size_t c = 0; c < numClasses; ++c) {
                mOutput[b * numClasses + c] /= sum;
            }
        }
    }
    
    Tensor result(mOutputShape);
    std::copy(mOutput.begin(), mOutput.end(), result.data());
    return result;
}

Tensor Softmax::backward(const Tensor& gradOutput) {
    // For simplicity with cross-entropy, we just return gradOutput
    return gradOutput;
}

std::string Softmax::getName() const {
    return "Softmax";
}

} // namespace btd
