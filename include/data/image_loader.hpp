#ifndef BTD_IMAGE_LOADER_HPP
#define BTD_IMAGE_LOADER_HPP

#include "tensor/tensor.hpp"
#include <string>
#include <vector>

namespace btd {

/**
 * @brief Image loading utility
 */
class ImageLoader {
public:
    /**
     * @brief Load an image from file
     * @param filepath Path to the image file
     * @return Loaded image as a tensor
     */
    static Tensor loadImage(const std::string& filepath);
    
    /**
     * @brief Load multiple images from a directory
     * @param dirpath Path to the directory containing images
     * @return Vector of loaded images as tensors
     */
    static std::vector<Tensor> loadImageDirectory(const std::string& dirpath);
};

} // namespace btd

#endif // BTD_IMAGE_LOADER_HPP
