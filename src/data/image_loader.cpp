#include "data/image_loader.hpp"
#include <fstream>
#include <filesystem>
#include <stdexcept>

namespace btd {

Tensor ImageLoader::loadImage(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open image file: " + filepath);
    }
    
    // Simple PPM format loader (P6)
    std::string magic;
    int width, height, maxval;
    file >> magic >> width >> height >> maxval;
    
    if (magic != "P6") {
        throw std::runtime_error("Only P6 PPM format is supported");
    }
    
    file.ignore(); // Skip newline
    
    Tensor image({static_cast<size_t>(height), static_cast<size_t>(width), 3});
    
    std::vector<unsigned char> buffer(width * height * 3);
    file.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
    
    // Convert to float [0, 1]
    for (size_t i = 0; i < buffer.size(); ++i) {
        image.data()[i] = static_cast<float>(buffer[i]) / 255.0f;
    }
    
    file.close();
    return image;
}

std::vector<Tensor> ImageLoader::loadImageDirectory(const std::string& dirpath) {
    std::vector<Tensor> images;
    
    try {
        for (const auto& entry : std::filesystem::directory_iterator(dirpath)) {
            if (entry.is_regular_file()) {
                std::string ext = entry.path().extension().string();
                if (ext == ".ppm" || ext == ".PPM") {
                    try {
                        images.push_back(loadImage(entry.path().string()));
                    } catch (const std::exception& e) {
                        // Skip files that can't be loaded
                        continue;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Error loading images from directory: " + std::string(e.what()));
    }
    
    return images;
}

} // namespace btd
