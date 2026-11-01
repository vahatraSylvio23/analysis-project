#ifndef BTD_SOFTMAX_HPP
#define BTD_SOFTMAX_HPP

#include "layer.hpp"

namespace btd {

/**
 * @brief Softmax activation layer
 */
class Softmax : public Layer {
public:
    Softmax();
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
};

} // namespace btd

#endif // BTD_SOFTMAX_HPP
