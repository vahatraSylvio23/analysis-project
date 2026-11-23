#ifndef BTD_CROSS_ENTROPY_HPP
#define BTD_CROSS_ENTROPY_HPP

#include "tensor/tensor.hpp"

namespace btd {

/**
 * @brief Cross-Entropy Loss function
 *
 * forward() computes the loss and caches the predictions and targets for
 * backward(), which applies the chain rule with the upstream gradient.
 */
class CrossEntropyLoss {
public:
    CrossEntropyLoss();

    /**
     * @brief Compute the cross-entropy loss:
     *        -1/N * sum(targets * log(predictions + 1e-7))
     * @param input Predicted probabilities
     * @param target Target labels
     * @return Scalar tensor (shape [1]) containing the loss
     * @throws std::invalid_argument if a tensor is empty or shapes differ
     */
    Tensor forward(const Tensor& input, const Tensor& target);

    /**
     * @brief Compute the gradient of the loss:
     *        (predictions - targets) / N * gradOutput
     * @param gradOutput Gradient from the upstream layer (same shape as the
     *                   predictions, or a scalar to broadcast)
     * @return Gradient tensor with the same shape as the predictions
     * @throws std::invalid_argument if gradOutput is empty or incompatible
     */
    Tensor backward(const Tensor& gradOutput);

    /**
     * @brief Convenience overload for a scalar upstream gradient
     * @param gradOutput Scalar gradient from the upstream layer
     * @return Gradient tensor with the same shape as the predictions
     */
    Tensor backward(float gradOutput);

    /**
     * @brief Get the input cached during the last forward pass
     */
    const Tensor& getLastInput() const;

    /**
     * @brief Get the output cached during the last forward pass
     */
    const Tensor& getLastOutput() const;

    /**
     * @brief Set the cached input
     */
    void setLastInput(const Tensor& input);

    /**
     * @brief Set the cached output
     */
    void setLastOutput(const Tensor& output);

    /**
     * @brief Get the targets cached during the last forward pass
     */
    const Tensor& getLastTarget() const;

    /**
     * @brief Set the cached targets
     */
    void setLastTarget(const Tensor& target);

private:
    Tensor last_input_;
    Tensor last_output_;
    Tensor last_target_;
};

} // namespace btd

#endif // BTD_CROSS_ENTROPY_HPP
