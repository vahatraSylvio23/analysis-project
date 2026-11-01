#ifndef BTD_RELU_HPP
#define BTD_RELU_HPP

#include "layer.hpp"

namespace btd {

/**
 * @brief ReLU (Rectified Linear Unit) activation layer
 */
class ReLU : public Layer {
public:
    ReLU();
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
};

} // namespace btd

#endif // BTD_RELU_HPP
