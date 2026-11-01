#ifndef BTD_IMAGE_PREPROCESSOR_HPP
#define BTD_IMAGE_PREPROCESSOR_HPP

#include "tensor/tensor.hpp"

namespace btd {

/**
 * @brief Image preprocessing utilities
 */
class ImagePreprocessor {
public:
    /**
     * @brief Normalize image to [0, 1] range
     * @param image Input image tensor
     * @return Normalized image tensor
     */
    static Tensor normalize(const Tensor& image);
    
    /**
     * @brief Resize image to target dimensions
     * @param image Input image tensor
     * @param height Target height
     * @param width Target width
     * @return Resized image tensor
     */
    static Tensor resize(const Tensor& image, int height, int width);
    
    /**
     * @brief Apply data augmentation
     * @param image Input image tensor
     * @return Augmented image tensor
     */
    static Tensor augment(const Tensor& image);
};

} // namespace btd

#endif // BTD_IMAGE_PREPROCESSOR_HPP
