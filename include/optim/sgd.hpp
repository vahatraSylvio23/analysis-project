#ifndef BTD_SGD_HPP
#define BTD_SGD_HPP

#include "tensor/tensor.hpp"

namespace btd {

/**
 * @brief Stochastic Gradient Descent optimizer
 */
class SGD {
public:
    /**
     * @brief Constructor
     * @param learningRate Learning rate
     * @param momentum Momentum coefficient
     */
    SGD(float learningRate = 0.01f, float momentum = 0.0f);
    
    /**
     * @brief Update parameters
     * @param parameters Parameters to update
     * @param gradients Gradients for the parameters
     */
    void step(Tensor& parameters, const Tensor& gradients);
    
    /**
     * @brief Set learning rate
     * @param lr New learning rate
     */
    void setLearningRate(float lr);
    
    /**
     * @brief Get current learning rate
     * @return Current learning rate
     */
    float getLearningRate() const;
    
private:
    float mLearningRate;
    float mMomentum;
};

} // namespace btd

#endif // BTD_SGD_HPP
