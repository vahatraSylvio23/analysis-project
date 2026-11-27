#ifndef BTD_SEQUENTIAL_HPP
#define BTD_SEQUENTIAL_HPP

#include "layer.hpp"
#include <vector>
#include <memory>

namespace btd {

/**
 * @brief Sequential model - stacks layers sequentially
 */
class Sequential {
public:
    /**
     * @brief Add a layer to the model
     * @param layer Shared pointer to the layer
     */
    void addLayer(std::shared_ptr<Layer> layer);
    
    /**
     * @brief Forward pass through all layers
     * @param input Input tensor
     * @return Output tensor
     */
    Tensor forward(const Tensor& input);
    
    /**
     * @brief Backward pass through all layers
     * @param gradOutput Gradient of the output
     * @return Gradient of the input
     */
    Tensor backward(const Tensor& gradOutput);
    
    /**
     * @brief Get number of layers
     * @return Number of layers in the model
     */
    size_t getNumLayers() const;

    /**
     * @brief Collect the trainable parameters of all layers
     */
    std::vector<Tensor*> getParameters();

    /**
     * @brief Collect the gradients of all layers (same order as getParameters())
     */
    std::vector<Tensor> getGradients() const;
    
private:
    std::vector<std::shared_ptr<Layer>> mLayers;
};

} // namespace btd

#endif // BTD_SEQUENTIAL_HPP
