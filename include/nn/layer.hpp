#ifndef BTD_LAYER_HPP
#define BTD_LAYER_HPP

#include "tensor/tensor.hpp"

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
};

} // namespace btd

#endif // BTD_LAYER_HPP
