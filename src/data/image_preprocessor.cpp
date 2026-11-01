#include "data/image_preprocessor.hpp"

namespace btd {

Tensor ImagePreprocessor::normalize(const Tensor& image) {
    // Placeholder implementation
    return image;
}

Tensor ImagePreprocessor::resize(const Tensor& /* image */, int height, int width) {
    // Placeholder implementation
    return Tensor({static_cast<size_t>(height), static_cast<size_t>(width), 3});
}

Tensor ImagePreprocessor::augment(const Tensor& image) {
    // Placeholder implementation
    return image;
}

} // namespace btd
