#include "data/image_preprocessor.hpp"
#include <algorithm>

namespace btd {

Tensor ImagePreprocessor::normalize(const Tensor& image) {
    Tensor normalized = image;
    
    float min_val = *std::min_element(image.data(), image.data() + image.size());
    float max_val = *std::max_element(image.data(), image.data() + image.size());
    
    float range = max_val - min_val;
    if (range < 1e-6f) {
        range = 1.0f;
    }
    
    for (size_t i = 0; i < normalized.size(); ++i) {
        normalized.data()[i] = (image.data()[i] - min_val) / range;
    }
    
    return normalized;
}

Tensor ImagePreprocessor::resize(const Tensor& image, int target_height, int target_width) {
    const auto& shape = image.shape();
    if (shape.size() != 3) {
        throw std::runtime_error("Image must be 3D tensor [H, W, C]");
    }
    
    int src_height = shape[0];
    int src_width = shape[1];
    int channels = shape[2];
    
    Tensor resized({static_cast<size_t>(target_height), 
                    static_cast<size_t>(target_width), 
                    static_cast<size_t>(channels)});
    
    // Nearest neighbor resampling
    for (int y = 0; y < target_height; ++y) {
        for (int x = 0; x < target_width; ++x) {
            int src_y = (y * src_height) / target_height;
            int src_x = (x * src_width) / target_width;
            
            for (int c = 0; c < channels; ++c) {
                size_t src_idx = (src_y * src_width + src_x) * channels + c;
                size_t dst_idx = (y * target_width + x) * channels + c;
                resized.data()[dst_idx] = image.data()[src_idx];
            }
        }
    }
    
    return resized;
}

Tensor ImagePreprocessor::augment(const Tensor& image) {
    // For now, just return copy without augmentation
    // In production, would add random crops, rotations, etc.
    return image;
}

} // namespace btd
