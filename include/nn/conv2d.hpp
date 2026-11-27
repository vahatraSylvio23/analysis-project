#ifndef BTD_CONV2D_HPP
#define BTD_CONV2D_HPP

#include "layer.hpp"
#include <vector>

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
     * @param padding Padding size (default: 0)
     */
    Conv2D(int inChannels, int outChannels, int kernelSize, int stride = 1, int padding = 0);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    std::vector<Tensor*> getParameters() override;
    std::vector<Tensor> getGradients() const override;
    
    /**
     * @brief Get kernels tensor
     */
    Tensor& getKernels();
    
    /**
     * @brief Get bias tensor
     */
    Tensor& getBias();
    
private:
    int mInChannels;
    int mOutChannels;
    int mKernelSize;
    int mStride;
    int mPadding;
    
    Tensor mKernels;        // outChannels x inChannels x H x W
    Tensor mBias;           // outChannels
    
    std::vector<float> mLastInput;      // Store input for backward
    std::vector<size_t> mLastInputShape;
    
    Tensor mKernelGrad;     // Gradients for kernels
    Tensor mBiasGrad;       // Gradients for bias
};

} // namespace btd

#endif // BTD_CONV2D_HPP
