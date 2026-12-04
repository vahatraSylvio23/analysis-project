#include "data/image_loader.hpp"

#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <jpeglib.h>
#include <png.h>

namespace btd {

namespace {

struct JpegErrorManager {
    jpeg_error_mgr base;
    std::jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

struct PngImageGuard {
    png_image image{};

    ~PngImageGuard() {
        png_image_free(&image);
    }
};

void handleJpegError(j_common_ptr decoder) {
    auto* error = reinterpret_cast<JpegErrorManager*>(decoder->err);
    (*decoder->err->format_message)(decoder, error->message);
    std::longjmp(error->jump, 1);
}

std::string lowercaseExtension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return extension;
}

Tensor loadJpeg(const std::string& filepath) {
    FILE* file = std::fopen(filepath.c_str(), "rb");
    if (!file) {
        throw std::runtime_error("Cannot open image file: " + filepath);
    }

    jpeg_decompress_struct decoder{};
    JpegErrorManager error{};
    decoder.err = jpeg_std_error(&error.base);
    error.base.error_exit = handleJpegError;

    unsigned char* volatile pixels = nullptr;
    volatile bool decoderCreated = false;
    if (setjmp(error.jump)) {
        std::free(pixels);
        if (decoderCreated) {
            jpeg_destroy_decompress(&decoder);
        }
        std::fclose(file);
        throw std::runtime_error(
            "Failed to decode JPEG image " + filepath + ": " + error.message);
    }

    jpeg_create_decompress(&decoder);
    decoderCreated = true;
    jpeg_stdio_src(&decoder, file);
    jpeg_read_header(&decoder, TRUE);
    decoder.out_color_space = JCS_RGB;
    jpeg_start_decompress(&decoder);

    const size_t width = decoder.output_width;
    const size_t height = decoder.output_height;
    if (decoder.output_components != 3 || width == 0 || height == 0 ||
        width > std::numeric_limits<size_t>::max() / height / 3) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error("Invalid JPEG dimensions or color format: " + filepath);
    }

    const size_t imageSize = width * height * 3;
    pixels = static_cast<unsigned char*>(std::malloc(imageSize));
    if (!pixels) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::bad_alloc();
    }

    while (decoder.output_scanline < decoder.output_height) {
        JSAMPROW row = pixels + decoder.output_scanline * width * 3;
        jpeg_read_scanlines(&decoder, &row, 1);
    }

    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    decoderCreated = false;
    std::fclose(file);

    std::unique_ptr<unsigned char, decltype(&std::free)> pixelBuffer(
        pixels, &std::free);
    Tensor image({height, width, 3});
    for (size_t i = 0; i < imageSize; ++i) {
        image.data()[i] = static_cast<float>(pixelBuffer.get()[i]) / 255.0f;
    }
    return image;
}

Tensor loadPng(const std::string& filepath) {
    PngImageGuard guard;
    png_image& image = guard.image;
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image, filepath.c_str())) {
        throw std::runtime_error(
            "Failed to decode PNG image " + filepath + ": " + image.message);
    }

    image.format = PNG_FORMAT_RGB;
    const size_t width = image.width;
    const size_t height = image.height;
    if (width == 0 || height == 0 ||
        width > std::numeric_limits<size_t>::max() / height / 3) {
        throw std::runtime_error("Invalid PNG dimensions: " + filepath);
    }

    const size_t imageSize = width * height * 3;
    std::vector<unsigned char> pixels(imageSize);
    if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr)) {
        throw std::runtime_error(
            "Failed to decode PNG image " + filepath + ": " + image.message);
    }

    Tensor result({height, width, 3});
    for (size_t i = 0; i < imageSize; ++i) {
        result.data()[i] = static_cast<float>(pixels[i]) / 255.0f;
    }
    return result;
}

bool hasPngSignature(const std::string& filepath) {
    unsigned char signature[8];
    std::ifstream file(filepath, std::ios::binary);
    file.read(reinterpret_cast<char*>(signature), sizeof(signature));
    return file.gcount() == static_cast<std::streamsize>(sizeof(signature)) &&
           png_sig_cmp(signature, 0, sizeof(signature)) == 0;
}

bool hasJpegSignature(const std::string& filepath) {
    unsigned char signature[2];
    std::ifstream file(filepath, std::ios::binary);
    file.read(reinterpret_cast<char*>(signature), sizeof(signature));
    return file.gcount() == static_cast<std::streamsize>(sizeof(signature)) &&
           signature[0] == 0xff && signature[1] == 0xd8;
}

} // namespace

Tensor ImageLoader::loadImage(const std::string& filepath) {
    const std::filesystem::path imagePath(filepath);
    const std::string extension = lowercaseExtension(imagePath);
    if (hasPngSignature(filepath)) {
        return loadPng(filepath);
    }
    if (hasJpegSignature(filepath)) {
        return loadJpeg(filepath);
    }
    if (extension != ".ppm") {
        throw std::invalid_argument("Unsupported image format: " + filepath);
    }

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open image file: " + filepath);
    }
    
    // Simple PPM format loader (P6)
    std::string magic;
    int width, height, maxval;
    file >> magic >> width >> height >> maxval;
    
    if (magic != "P6" || width <= 0 || height <= 0 || maxval != 255) {
        throw std::runtime_error("Invalid or unsupported P6 PPM image: " + filepath);
    }
    
    file.ignore(); // Skip newline
    
    Tensor image({static_cast<size_t>(height), static_cast<size_t>(width), 3});
    
    std::vector<unsigned char> buffer(width * height * 3);
    file.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
    if (!file) {
        throw std::runtime_error("Incomplete PPM image data: " + filepath);
    }
    
    // Convert to float [0, 1]
    for (size_t i = 0; i < buffer.size(); ++i) {
        image.data()[i] = static_cast<float>(buffer[i]) / 255.0f;
    }
    
    file.close();
    return image;
}

std::vector<Tensor> ImageLoader::loadImageDirectory(const std::string& dirpath) {
    std::vector<Tensor> images;

    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(dirpath)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string extension = lowercaseExtension(entry.path());
        if (extension == ".jpg" || extension == ".jpeg" ||
            extension == ".png" || extension == ".ppm") {
            paths.push_back(entry.path());
        }
    }

    std::sort(paths.begin(), paths.end());
    images.reserve(paths.size());
    for (const auto& path : paths) {
        images.push_back(loadImage(path.string()));
    }
    
    return images;
}

} // namespace btd
