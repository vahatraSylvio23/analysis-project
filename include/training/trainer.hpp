#ifndef BTD_TRAINER_HPP
#define BTD_TRAINER_HPP

#include "nn/sequential.hpp"
#include "data/dataset.hpp"

namespace btd {

/**
 * @brief Trainer class for model training
 */
class Trainer {
public:
    /**
     * @brief Constructor
     * @param model Pointer to the Sequential model
     * @param dataset Pointer to the dataset
     */
    Trainer(Sequential* model, Dataset* dataset);
    
    /**
     * @brief Train the model
     * @param epochs Number of training epochs
     * @param batchSize Batch size for training
     */
    void train(int epochs, int batchSize = 32);
    
    /**
     * @brief Evaluate model performance
     * @param dataset Evaluation dataset
     * @return Evaluation metrics
     */
    void evaluate(const Dataset& dataset);
    
private:
    Sequential* mModel;
    Dataset* mDataset;
};

} // namespace btd

#endif // BTD_TRAINER_HPP
