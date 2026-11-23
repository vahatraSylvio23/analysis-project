#ifndef BTD_SGD_HPP
#define BTD_SGD_HPP

#include "tensor/tensor.hpp"
#include <vector>

namespace btd {

/**
 * @brief Stochastic Gradient Descent optimizer
 */
class SGD {
public:
    /**
     * @brief Constructor
     * @param learning_rate Learning rate
     * @param momentum Momentum coefficient (optional, kept for compatibility)
     */
    SGD(float learning_rate = 0.01f, float momentum = 0.0f);

    /**
     * @brief Update parameters: param -= learning_rate * grad
     * @param params Parameters to update
     * @param grads Gradients for the parameters
     * @throws std::invalid_argument if the sizes differ or a pointer is null
     */
    void step(std::vector<Tensor*> params, std::vector<Tensor> grads);

    /**
     * @brief Update a single parameter tensor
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
