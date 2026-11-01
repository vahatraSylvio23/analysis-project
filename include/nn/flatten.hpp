#ifndef BTD_FLATTEN_HPP
#define BTD_FLATTEN_HPP

#include "layer.hpp"

namespace btd {

/**
 * @brief Flatten layer - reshapes multi-dimensional input to 1D
 */
class Flatten : public Layer {
public:
    Flatten();
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
};

} // namespace btd

#endif // BTD_FLATTEN_HPP
