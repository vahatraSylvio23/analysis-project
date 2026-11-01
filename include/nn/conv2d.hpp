#ifndef BTD_CONV2D_HPP
#define BTD_CONV2D_HPP

#include "layer.hpp"

namespace btd {

/**
 * @brief 2D Convolution layer
 */
class Conv2D : public Layer {
public:
    /**
     * @brief Constructor
     * @param inChannels Number of input channels
     * @param outChannels Number of output channels
     * @param kernelSize Size of the convolution kernel
     * @param stride Stride of the convolution
     */
    Conv2D(int inChannels, int outChannels, int kernelSize, int stride = 1);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    
private:
    int mInChannels;
    int mOutChannels;
    int mKernelSize;
    int mStride;
};

} // namespace btd

#endif // BTD_CONV2D_HPP
