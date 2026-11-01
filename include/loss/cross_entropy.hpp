#ifndef BTD_CROSS_ENTROPY_HPP
#define BTD_CROSS_ENTROPY_HPP

#include "tensor/tensor.hpp"

namespace btd {

/**
 * @brief Cross-Entropy Loss function
 */
class CrossEntropy {
public:
    /**
     * @brief Calculate cross-entropy loss
     * @param predictions Predicted probabilities
     * @param targets Target labels
     * @return Loss value
     */
    static float forward(const Tensor& predictions, const Tensor& targets);
    
    /**
     * @brief Calculate gradient of cross-entropy loss
     * @param predictions Predicted probabilities
     * @param targets Target labels
     * @return Gradient tensor
     */
    static Tensor backward(const Tensor& predictions, const Tensor& targets);
};

} // namespace btd

#endif // BTD_CROSS_ENTROPY_HPP
