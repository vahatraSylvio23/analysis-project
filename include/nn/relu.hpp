#ifndef BTD_RELU_HPP
#define BTD_RELU_HPP

#include "layer.hpp"
#include <vector>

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
    
private:
    std::vector<float> mInputMask;  // Store which elements were > 0
    std::vector<size_t> mInputShape;
};

} // namespace btd

#endif // BTD_RELU_HPP
