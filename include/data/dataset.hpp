#ifndef BTD_DATASET_HPP
#define BTD_DATASET_HPP

#include "tensor/tensor.hpp"
#include <vector>
#include <string>
#include <utility>
#include <tuple>

namespace btd {

/**
 * @brief Dataset class for managing training data with synthetic mock support
 */
class Dataset {
public:
    /**
     * @brief Constructor for real dataset from directory
     * @param dataDir Directory containing the dataset
     */
    explicit Dataset(const std::string& dataDir);
    
    /**
     * @brief Constructor for synthetic/mock dataset
     * @param numSamples Number of synthetic samples to generate
     * @param numClasses Number of classes
     */
    Dataset(int numSamples, int numClasses);
    
    /**
     * @brief Load dataset from disk
     */
    void load();
    
    /**
     * @brief Get a batch of samples by indices
     * @param indices Vector of sample indices
     * @return Pair of (images_tensor [batch, channels, height, width],
     *                  labels_tensor [batch, classes])
     */
    std::pair<Tensor, Tensor> getBatch(const std::vector<int>& indices);
    
    /**
     * @brief Get a random batch
     * @param batchSize Size of the batch
     * @return Vector of batch tensors
     */
    std::vector<Tensor> getBatch(int batchSize);
    
    /**
     * @brief Get all batches for training loops
     * @param batchSize Size of each batch
     * @return Vector of batch pairs
     */
    std::vector<std::pair<Tensor, Tensor>> getAllBatches(int batchSize);
    
    /**
     * @brief Get number of samples in the dataset
     * @return Total number of samples
     */
    size_t getSize() const;
    
    /**
     * @brief Split dataset into train/validation/test sets
     * @param trainRatio Ratio for training set
     * @param valRatio Ratio for validation set
     */
    void split(float trainRatio = 0.7f, float valRatio = 0.15f);
    
    /**
     * @brief Split dataset and return new Dataset objects
     * @param trainRatio Ratio for training set
     * @param valRatio Ratio for validation set
     * @return Tuple of (train_dataset, val_dataset, test_dataset)
     */
    std::tuple<Dataset, Dataset, Dataset> splitInto(float trainRatio = 0.7f, float valRatio = 0.15f);
    
    /**
     * @brief Get images vector
     */
    const std::vector<Tensor>& getImages() const { return mImages; }
    
    /**
     * @brief Get labels vector
     */
    const std::vector<Tensor>& getLabels() const { return mLabels; }
    const std::vector<std::string>& getClassNames() const { return mClassNames; }
    
private:
    void _generateSyntheticData(int numSamples, int numClasses);
    
    std::string mDataDir;
    std::vector<Tensor> mImages;        // Individual images: [height, width, channels]
    std::vector<Tensor> mLabels;        // [num_samples, num_classes] one-hot
    std::vector<std::string> mClassNames;
    int mNumClasses = 10;
};

} // namespace btd

#endif // BTD_DATASET_HPP
