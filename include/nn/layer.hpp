#ifndef BTD_LAYER_HPP
#define BTD_LAYER_HPP

#include "tensor/tensor.hpp"
#include <string>
#include <vector>

namespace btd {

/**
 * @brief Base class for all neural network layers
 */
class Layer {
public:
    virtual ~Layer() = default;
    
    /**
     * @brief Forward pass through the layer
     * @param input Input tensor
     * @return Output tensor
     */
    virtual Tensor forward(const Tensor& input) = 0;
    
    /**
     * @brief Backward pass through the layer
     * @param gradOutput Gradient of the output
     * @return Gradient of the input
     */
    virtual Tensor backward(const Tensor& gradOutput) = 0;
    
    /**
     * @brief Get layer name
     * @return The name of the layer
     */
    virtual std::string getName() const = 0;

    /**
     * @brief Get the trainable parameters of the layer
     * @return Pointers to the parameter tensors (empty for layers without parameters)
     */
    virtual std::vector<Tensor*> getParameters() { return {}; }

    /**
     * @brief Get the gradients computed by the last backward pass
     * @return Gradient tensors, in the same order as getParameters()
     */
    virtual std::vector<Tensor> getGradients() const { return {}; }
};

} // namespace btd

#endif // BTD_LAYER_HPP
