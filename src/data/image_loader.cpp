#include "data/image_loader.hpp"

namespace btd {

Tensor ImageLoader::loadImage(const std::string& /* filepath */) {
    // Placeholder implementation - returns empty tensor
    return Tensor({128, 128, 3});
}

std::vector<Tensor> ImageLoader::loadImageDirectory(const std::string& /* dirpath */) {
    // Placeholder implementation - returns empty vector
    return std::vector<Tensor>();
}

} // namespace btd
