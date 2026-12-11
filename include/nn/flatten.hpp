#ifndef BTD_FLATTEN_HPP
#define BTD_FLATTEN_HPP

#include "layer.hpp"
#include <vector>

namespace btd {

/**
 * @brief Flatten feature dimensions while preserving a leading batch dimension
 */
class Flatten : public Layer {
public:
    Flatten();
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    
private:
    std::vector<size_t> mOriginalShape;
    std::vector<size_t> mOutputShape;
};

} // namespace btd

#endif // BTD_FLATTEN_HPP
