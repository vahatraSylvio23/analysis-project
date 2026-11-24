#include "data/dataset.hpp"
#include <random>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace btd {

// Constructor for real dataset
Dataset::Dataset(const std::string& dataDir) 
    : mDataDir(dataDir), mNumClasses(10) {
    // Create synthetic mock data for testing
    _generateSyntheticData(100, 10);
}

// Constructor for synthetic/mock dataset
Dataset::Dataset(int numSamples, int numClasses)
    : mDataDir(""), mNumClasses(numClasses) {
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
    // For real dataset loading - placeholder
}

std::pair<Tensor, Tensor> Dataset::getBatch(const std::vector<int>& indices) {
    if (indices.empty()) {
        throw std::runtime_error("Cannot create batch from empty indices");
    }
    
    int batch_size = indices.size();
    Tensor batch_images({static_cast<size_t>(batch_size), 32, 32, 3});
    Tensor batch_labels({static_cast<size_t>(batch_size), static_cast<size_t>(mNumClasses)});
    
    for (int b = 0; b < batch_size; ++b) {
        int idx = indices[b];
        if (idx < 0 || idx >= static_cast<int>(mImages.size())) {
            throw std::out_of_range("Index out of bounds");
        }
        
        // Copy image
        const auto& src_img = mImages[idx];
        int img_size = 32 * 32 * 3;
        for (int i = 0; i < img_size; ++i) {
            batch_images.data()[b * img_size + i] = src_img.data()[i];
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
    Dataset train_set(""), val_set(""), test_set("");
    train_set.mNumClasses = mNumClasses;
    val_set.mNumClasses = mNumClasses;
    test_set.mNumClasses = mNumClasses;
    
    std::vector<int> indices(mImages.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::shuffle(indices.begin(), indices.end(), gen);
    
    int train_size = static_cast<int>(mImages.size() * trainRatio);
    int val_size = static_cast<int>(mImages.size() * valRatio);
    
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
