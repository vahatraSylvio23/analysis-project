#ifndef BTD_MAXPOOL2D_HPP
#define BTD_MAXPOOL2D_HPP

#include "layer.hpp"
#include <vector>

namespace btd {

/**
 * @brief 2D Max Pooling layer
 */
class MaxPool2D : public Layer {
public:
    /**
     * @brief Constructor
     * @param poolSize Size of the pooling window
     * @param stride Stride of the pooling operation
     */
    MaxPool2D(int poolSize, int stride = -1);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    
private:
    int mPoolSize;
    int mStride;
    
    std::vector<float> mLastInput;
    std::vector<size_t> mLastInputShape;
    std::vector<int> mMaxIndices;  // Store indices of max values
};

} // namespace btd

#endif // BTD_MAXPOOL2D_HPP
