#ifndef BTD_LINEAR_HPP
#define BTD_LINEAR_HPP

#include "layer.hpp"
#include <vector>

namespace btd {

/**
 * @brief Fully connected (Dense) layer
 */
class Linear : public Layer {
public:
    /**
     * @brief Constructor
     * @param inFeatures Number of input features
     * @param outFeatures Number of output features
     */
    Linear(int inFeatures, int outFeatures);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    std::vector<Tensor*> getParameters() override;
    std::vector<Tensor> getGradients() const override;
    
    /**
     * @brief Get weights tensor
     * @return Reference to weights (outFeatures x inFeatures)
     */
    Tensor& getWeights();
    
    /**
     * @brief Get bias tensor
     * @return Reference to bias (outFeatures)
     */
    Tensor& getBias();
    
    /**
     * @brief Get weight gradients
     * @return Weight gradients
     */
    const Tensor& getWeightGradients() const;
    
    /**
     * @brief Get bias gradients
     * @return Bias gradients
     */
    const Tensor& getBiasGradients() const;
    
private:
    int mInFeatures;
    int mOutFeatures;
    
    Tensor mWeights;        // outFeatures x inFeatures
    Tensor mBias;           // outFeatures
    
    std::vector<float> mLastInput;      // Store input for backward
    std::vector<size_t> mLastInputShape;
    
    Tensor mWeightGrad;     // Gradients for weights
    Tensor mBiasGrad;       // Gradients for bias
};

} // namespace btd

#endif // BTD_LINEAR_HPP
