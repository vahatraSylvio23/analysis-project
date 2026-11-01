#ifndef BTD_LINEAR_HPP
#define BTD_LINEAR_HPP

#include "layer.hpp"

namespace btd {

/**
 * @brief Fully connected (Dense) layer
 */
class Linear : public Layer {
public:
    /**
     * @brief Constructor
     * @param inFeatures Number of input features
     * @param outFeatures Number of output features
     */
    Linear(int inFeatures, int outFeatures);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    
private:
    int mInFeatures;
    int mOutFeatures;
};

} // namespace btd

#endif // BTD_LINEAR_HPP
