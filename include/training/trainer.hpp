#ifndef BTD_TRAINER_HPP
#define BTD_TRAINER_HPP

#include "nn/sequential.hpp"
#include "loss/cross_entropy.hpp"
#include "optim/sgd.hpp"
#include <vector>
#include <utility>

namespace btd {

/**
 * @brief Training metrics
 */
struct TrainingMetrics {
    float loss = 0.0f;
    float accuracy = 0.0f;
    float precision = 0.0f;
    float recall = 0.0f;
    float f1_score = 0.0f;
};

/**
 * @brief Trainer class for model training
 */
class Trainer {
public:
    /**
     * @brief Constructor
     * @param model Pointer to the Sequential model
     * @param loss Pointer to the loss function
     * @param optimizer Pointer to the optimizer
     */
    Trainer(Sequential* model, CrossEntropyLoss* loss, SGD* optimizer);
    
    /**
     * @brief Train one epoch
     * @param batches Vector of batch pairs (inputs, targets)
     * @return Average loss for the epoch
     */
    float trainEpoch(const std::vector<std::pair<Tensor, Tensor>>& batches);
    
    /**
     * @brief Evaluate model performance
     * @param batches Vector of batch pairs (inputs, targets)
     * @return Evaluation metrics
     */
    TrainingMetrics evaluate(const std::vector<std::pair<Tensor, Tensor>>& batches);
    
private:
    Sequential* mModel;
    CrossEntropyLoss* mLoss;
    SGD* mOptimizer;
};

} // namespace btd

#endif // BTD_TRAINER_HPP
