#ifndef BTD_FLATTEN_HPP
#define BTD_FLATTEN_HPP

#include "layer.hpp"
#include <vector>

namespace btd {

/**
 * @brief Flatten layer - reshapes multi-dimensional input to 1D (or 2D with batch)
 */
class Flatten : public Layer {
public:
    Flatten();
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    
private:
    std::vector<size_t> mOriginalShape;  // Store original shape for backward
};

} // namespace btd

#endif // BTD_FLATTEN_HPP
