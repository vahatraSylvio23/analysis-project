#ifndef BTD_METRICS_HPP
#define BTD_METRICS_HPP

#include "tensor/tensor.hpp"
#include <vector>

namespace btd {

/**
 * @brief Metrics for model evaluation
 */

// Standalone metric functions
float computeAccuracy(const Tensor& predictions, const Tensor& targets);
float computePrecision(const Tensor& predictions, const Tensor& targets);
float computeRecall(const Tensor& predictions, const Tensor& targets);
float computeF1Score(const Tensor& predictions, const Tensor& targets);
std::vector<std::vector<int>> computeConfusionMatrix(const Tensor& predictions, const Tensor& targets);

/**
 * @brief Metrics class for compatibility
 */
class Metrics {
public:
    /**
     * @brief Calculate accuracy
     * @param predictions Predicted labels
     * @param targets Target labels
     * @return Accuracy value
     */
    static float accuracy(const std::vector<int>& predictions, 
                         const std::vector<int>& targets);
    
    /**
     * @brief Calculate precision
     * @param predictions Predicted labels
     * @param targets Target labels
     * @return Precision value
     */
    static float precision(const std::vector<int>& predictions, 
                          const std::vector<int>& targets);
    
    /**
     * @brief Calculate recall
     * @param predictions Predicted labels
     * @param targets Target labels
     * @return Recall value
     */
    static float recall(const std::vector<int>& predictions, 
                       const std::vector<int>& targets);
    
    /**
     * @brief Calculate F1 score
     * @param predictions Predicted labels
     * @param targets Target labels
     * @return F1 score
     */
    static float f1Score(const std::vector<int>& predictions, 
                        const std::vector<int>& targets);
};

} // namespace btd

#endif // BTD_METRICS_HPP
