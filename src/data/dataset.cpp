#include "data/dataset.hpp"
#include "data/image_loader.hpp"
#include "data/image_preprocessor.hpp"

#include <cctype>
#include <filesystem>
#include <random>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace btd {

// Constructor for real dataset
Dataset::Dataset(const std::string& dataDir) 
    : mDataDir(dataDir), mNumClasses(0) {
    load();
}

// Constructor for synthetic/mock dataset
Dataset::Dataset(int numSamples, int numClasses)
    : mDataDir(""), mNumClasses(numClasses) {
    if (numSamples < 0 || numClasses <= 0) {
        throw std::invalid_argument("Synthetic dataset dimensions must be positive");
    }
    mClassNames.reserve(static_cast<size_t>(numClasses));
    for (int classIndex = 0; classIndex < numClasses; ++classIndex) {
        mClassNames.push_back("class_" + std::to_string(classIndex));
    }
    _generateSyntheticData(numSamples, numClasses);
}

void Dataset::_generateSyntheticData(int numSamples, int numClasses) {
    mImages.clear();
    mLabels.clear();
    
    for (int i = 0; i < numSamples; ++i) {
        // Create random image [32, 32, 3] with values in [0, 1]
        Tensor image({32, 32, 3});
        image.fillRandom();
        for (size_t j = 0; j < image.size(); ++j) {
            image.data()[j] = (image.data()[j] + 1.0f) / 2.0f;
        }
        mImages.push_back(image);
        
        // Create one-hot label
        Tensor label({static_cast<size_t>(numClasses)});
        label.fill(0.0f);
        int true_class = i % numClasses;
        label.data()[true_class] = 1.0f;
        mLabels.push_back(label);
    }
}

void Dataset::load() {
    namespace fs = std::filesystem;

    const fs::path dataPath(mDataDir);
    if (!fs::exists(dataPath) || !fs::is_directory(dataPath)) {
        throw std::runtime_error("Dataset path is not a directory: " + mDataDir);
    }

    std::vector<fs::path> classDirectories;
    for (const auto& entry : fs::directory_iterator(dataPath)) {
        if (entry.is_directory()) {
            classDirectories.push_back(entry.path());
        }
    }
    std::sort(classDirectories.begin(), classDirectories.end(),
              [](const fs::path& left, const fs::path& right) {
                  return left.filename().string() < right.filename().string();
              });

    if (classDirectories.empty()) {
        throw std::runtime_error("Dataset contains no class directories: " + mDataDir);
    }

    std::vector<Tensor> images;
    std::vector<Tensor> labels;
    std::vector<std::string> classNames;
    const int classCount = static_cast<int>(classDirectories.size());
    classNames.reserve(classDirectories.size());
    for (const fs::path& classDirectory : classDirectories) {
        classNames.push_back(classDirectory.filename().string());
    }

    for (size_t classIndex = 0; classIndex < classDirectories.size(); ++classIndex) {
        std::vector<fs::path> imagePaths;
        for (const auto& entry : fs::directory_iterator(classDirectories[classIndex])) {
            if (!entry.is_regular_file()) {
                continue;
            }
            std::string extension = entry.path().extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char ch) {
                               return static_cast<char>(std::tolower(ch));
                           });
            if (extension == ".jpg" || extension == ".jpeg" ||
                extension == ".png" || extension == ".ppm") {
                imagePaths.push_back(entry.path());
            }
        }
        std::sort(imagePaths.begin(), imagePaths.end());

        if (imagePaths.empty()) {
            throw std::runtime_error(
                "No supported images found in class directory: " +
                classDirectories[classIndex].string());
        }

        for (const auto& imagePath : imagePaths) {
            const Tensor sourceImage = ImageLoader::loadImage(imagePath.string());
            if (sourceImage.ndim() != 3 || sourceImage.shape()[2] != 3) {
                throw std::runtime_error(
                    "Expected an RGB image in class directory: " +
                    classDirectories[classIndex].string());
            }

            images.push_back(ImagePreprocessor::resize(sourceImage, 32, 32));
            Tensor label({static_cast<size_t>(classCount)});
            label.fill(0.0f);
            label.data()[classIndex] = 1.0f;
            labels.push_back(std::move(label));
        }
    }

    mImages = std::move(images);
    mLabels = std::move(labels);
    mClassNames = std::move(classNames);
    mNumClasses = classCount;
}

std::pair<Tensor, Tensor> Dataset::getBatch(const std::vector<int>& indices) {
    if (indices.empty()) {
        throw std::runtime_error("Cannot create batch from empty indices");
    }
    
    int batch_size = indices.size();
    Tensor batch_images({static_cast<size_t>(batch_size), 3, 32, 32});
    Tensor batch_labels({static_cast<size_t>(batch_size), static_cast<size_t>(mNumClasses)});
    
    for (int b = 0; b < batch_size; ++b) {
        int idx = indices[b];
        if (idx < 0 || idx >= static_cast<int>(mImages.size())) {
            throw std::out_of_range("Index out of bounds");
        }
        
        // Copy image
        const auto& src_img = mImages[idx];
        constexpr size_t spatialSize = 32 * 32;
        for (size_t y = 0; y < 32; ++y) {
            for (size_t x = 0; x < 32; ++x) {
                for (size_t channel = 0; channel < 3; ++channel) {
                    const size_t sourceIndex = (y * 32 + x) * 3 + channel;
                    const size_t targetIndex =
                        b * 3 * spatialSize + channel * spatialSize + y * 32 + x;
                    batch_images.data()[targetIndex] = src_img.data()[sourceIndex];
                }
            }
        }
        
        // Copy label
        const auto& src_label = mLabels[idx];
        for (int i = 0; i < mNumClasses; ++i) {
            batch_labels.data()[b * mNumClasses + i] = src_label.data()[i];
        }
    }
    
    return {batch_images, batch_labels};
}

std::vector<std::pair<Tensor, Tensor>> Dataset::getAllBatches(int batchSize) {
    if (batchSize <= 0) {
        throw std::invalid_argument("Batch size must be positive");
    }

    std::vector<std::pair<Tensor, Tensor>> batches;
    int num_batches = (mImages.size() + batchSize - 1) / batchSize;
    
    for (int b = 0; b < num_batches; ++b) {
        std::vector<int> indices;
        for (int i = 0; i < batchSize && b * batchSize + i < static_cast<int>(mImages.size()); ++i) {
            indices.push_back(b * batchSize + i);
        }
        batches.push_back(getBatch(indices));
    }
    
    return batches;
}

std::vector<Tensor> Dataset::getBatch(int batchSize) {
    std::vector<int> indices(batchSize);
    std::iota(indices.begin(), indices.end(), 0);
    auto [imgs, labels] = getBatch(indices);
    return {imgs, labels};
}

size_t Dataset::getSize() const {
    return mImages.size();
}

void Dataset::split(float /* trainRatio */, float /* valRatio */) {
    // Placeholder - actual split creates new Dataset objects via splitInto()
}

std::tuple<Dataset, Dataset, Dataset> Dataset::splitInto(float trainRatio, float valRatio) {
    Dataset train_set(0, mNumClasses);
    Dataset val_set(0, mNumClasses);
    Dataset test_set(0, mNumClasses);
    train_set.mNumClasses = mNumClasses;
    val_set.mNumClasses = mNumClasses;
    test_set.mNumClasses = mNumClasses;
    train_set.mClassNames = mClassNames;
    val_set.mClassNames = mClassNames;
    test_set.mClassNames = mClassNames;
    
    std::vector<int> indices(mImages.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::shuffle(indices.begin(), indices.end(), gen);
    
    const int train_size = static_cast<int>(mImages.size() * trainRatio);
    const int val_size = trainRatio + valRatio >= 1.0f - 1e-6f
                             ? static_cast<int>(mImages.size()) - train_size
                             : static_cast<int>(mImages.size() * valRatio);
    
    for (int i = 0; i < train_size; ++i) {
        int idx = indices[i];
        train_set.mImages.push_back(mImages[idx]);
        train_set.mLabels.push_back(mLabels[idx]);
    }
    
    for (int i = train_size; i < train_size + val_size; ++i) {
        int idx = indices[i];
        val_set.mImages.push_back(mImages[idx]);
        val_set.mLabels.push_back(mLabels[idx]);
    }
    
    for (size_t i = train_size + val_size; i < mImages.size(); ++i) {
        int idx = indices[i];
        test_set.mImages.push_back(mImages[idx]);
        test_set.mLabels.push_back(mLabels[idx]);
    }
    
    return {train_set, val_set, test_set};
}

} // namespace btd
