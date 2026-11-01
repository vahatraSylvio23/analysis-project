#ifndef BTD_DATASET_HPP
#define BTD_DATASET_HPP

#include "tensor/tensor.hpp"
#include <vector>
#include <string>

namespace btd {

/**
 * @brief Dataset class for managing training data
 */
class Dataset {
public:
    /**
     * @brief Constructor
     * @param dataDir Directory containing the dataset
     */
    explicit Dataset(const std::string& dataDir);
    
    /**
     * @brief Load dataset from disk
     */
    void load();
    
    /**
     * @brief Get a batch of samples
     * @param batchSize Size of the batch
     * @return Vector of tensors representing the batch
     */
    std::vector<Tensor> getBatch(int batchSize);
    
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
    
private:
    std::string mDataDir;
    std::vector<Tensor> mSamples;
    std::vector<int> mLabels;
};

} // namespace btd

#endif // BTD_DATASET_HPP
