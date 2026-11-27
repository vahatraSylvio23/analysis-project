#include "nn/linear.hpp"
#include <random>
#include <cmath>
#include <algorithm>

namespace btd {

Linear::Linear(int inFeatures, int outFeatures)
    : mInFeatures(inFeatures), mOutFeatures(outFeatures),
      mWeights({static_cast<size_t>(outFeatures), static_cast<size_t>(inFeatures)}),
      mBias({static_cast<size_t>(outFeatures)}),
      mWeightGrad({static_cast<size_t>(outFeatures), static_cast<size_t>(inFeatures)}),
      mBiasGrad({static_cast<size_t>(outFeatures)}) {
    
    // Initialize weights with small random values (He initialization)
    float stddev = std::sqrt(2.0f / inFeatures);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dis(0.0f, stddev);
    
    float* weightsData = mWeights.data();
    for (size_t i = 0; i < mWeights.size(); ++i) {
        weightsData[i] = dis(gen);
    }
    
    // Initialize bias to zero
    mBias.fill(0.0f);
    mWeightGrad.fill(0.0f);
    mBiasGrad.fill(0.0f);
}

Tensor Linear::forward(const Tensor& input) {
    // Forward: output = input @ weights^T + bias
    // input shape: (batch_size, inFeatures) or just (inFeatures,)
    // weights shape: (outFeatures, inFeatures)
    // output shape: (batch_size, outFeatures) or (outFeatures,)
    
    // Store input for backward
    mLastInputShape = input.shape();
    mLastInput.resize(input.size());
    std::copy(input.data(), input.data() + input.size(), mLastInput.begin());
    
    // Transpose weights for multiplication
    Tensor weightsT = mWeights.transpose(0, 1);
    
    // Matrix multiplication
    Tensor output = input.matmul(weightsT);
    
    // Add bias to each row
    float* outputData = output.data();
    const float* biasData = mBias.data();
    
    size_t outFeat = static_cast<size_t>(mOutFeatures);
    size_t batchSize = input.size() / mInFeatures;
    
    for (size_t b = 0; b < batchSize; ++b) {
        for (size_t f = 0; f < outFeat; ++f) {
            outputData[b * outFeat + f] += biasData[f];
        }
    }
    
    return output;
}

Tensor Linear::backward(const Tensor& gradOutput) {
    // Backward pass
    // Compute weight gradients: gradW = gradOutput^T @ input
    Tensor inputTensor(mLastInputShape);
    std::copy(mLastInput.begin(), mLastInput.end(), inputTensor.data());
    
    Tensor gradOutputT = gradOutput.transpose(0, 1);
    mWeightGrad = gradOutputT.matmul(inputTensor);
    
    // Compute bias gradients: gradB = sum(gradOutput, axis=0)
    mBiasGrad = gradOutput.sum(0);
    
    // Compute gradient for input: gradInput = gradOutput @ weights
    Tensor gradInput = gradOutput.matmul(mWeights);
    
    return gradInput;
}

std::string Linear::getName() const {
    return "Linear";
}

std::vector<Tensor*> Linear::getParameters() {
    return {&mWeights, &mBias};
}

std::vector<Tensor> Linear::getGradients() const {
    return {mWeightGrad, mBiasGrad};
}

Tensor& Linear::getWeights() {
    return mWeights;
}

Tensor& Linear::getBias() {
    return mBias;
}

const Tensor& Linear::getWeightGradients() const {
    return mWeightGrad;
}

const Tensor& Linear::getBiasGradients() const {
    return mBiasGrad;
}

} // namespace btd
