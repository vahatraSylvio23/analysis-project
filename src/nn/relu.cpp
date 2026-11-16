#include "nn/relu.hpp"
#include <algorithm>

namespace btd {

ReLU::ReLU() {
}

Tensor ReLU::forward(const Tensor& input) {
    // Forward: output = max(0, input)
    // Store the mask: 1.0 if input > 0, else 0.0
    
    Tensor output = input.clone();
    mInputShape = input.shape();
    mInputMask.resize(input.size());
    
    float* outputData = output.data();
    const float* inputData = input.data();
    
    for (size_t i = 0; i < input.size(); ++i) {
        if (inputData[i] > 0.0f) {
            outputData[i] = inputData[i];
            mInputMask[i] = 1.0f;
        } else {
            outputData[i] = 0.0f;
            mInputMask[i] = 0.0f;
        }
    }
    
    return output;
}

Tensor ReLU::backward(const Tensor& gradOutput) {
    // Backward: grad_input = grad_output * mask
    // Where mask = 1.0 if input > 0, else 0.0
    Tensor gradInput = gradOutput.clone();
    float* gradData = gradInput.data();
    
    for (size_t i = 0; i < gradOutput.size(); ++i) {
        gradData[i] *= mInputMask[i];
    }
    
    return gradInput;
}

std::string ReLU::getName() const {
    return "ReLU";
}

} // namespace btd
