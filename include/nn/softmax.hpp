#ifndef BTD_SOFTMAX_HPP
#define BTD_SOFTMAX_HPP

#include "layer.hpp"
#include <vector>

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
    
private:
    std::vector<float> mOutput;  // Store output for backward pass
    std::vector<size_t> mOutputShape;
};

} // namespace btd

#endif // BTD_SOFTMAX_HPP
