#include "training/metrics.hpp"
#include <algorithm>
#include <cmath>

namespace btd {

// Standalone implementations for Tensor-based metrics

float computeAccuracy(const Tensor& predictions, const Tensor& targets) {
    if (predictions.size() == 0 || targets.size() == 0) {
        return 0.0f;
    }
    
    const auto& pred_shape = predictions.shape();
    const auto& target_shape = targets.shape();
    if (pred_shape.size() < 2 || target_shape.size() < 2) {
        return 0.0f;
    }
    
    int batch_size = pred_shape[0];
    int num_classes = pred_shape[1];
    
    const float* pred_data = predictions.data();
    const float* target_data = targets.data();
    
    int correct = 0;
    for (int b = 0; b < batch_size; ++b) {
        int pred_class = 0;
        int target_class = 0;
        float max_pred = -1e9f;
        float max_target = -1e9f;
        
        for (int c = 0; c < num_classes; ++c) {
            int idx = b * num_classes + c;
            if (pred_data[idx] > max_pred) {
                max_pred = pred_data[idx];
                pred_class = c;
            }
            if (target_data[idx] > max_target) {
                max_target = target_data[idx];
                target_class = c;
            }
        }
        
        if (pred_class == target_class) {
            correct++;
        }
    }
    
    return static_cast<float>(correct) / batch_size;
}

float computePrecision(const Tensor& predictions, const Tensor& targets) {
    const auto& shape = predictions.shape();
    if (shape.size() < 2) return 0.0f;
    
    int batch_size = shape[0];
    int num_classes = shape[1];
    
    const float* pred_data = predictions.data();
    const float* target_data = targets.data();
    
    float total_precision = 0.0f;
    
    for (int class_idx = 0; class_idx < num_classes; ++class_idx) {
        int tp = 0, fp = 0;
        
        for (int b = 0; b < batch_size; ++b) {
            int pred_class = 0;
            int target_class = 0;
            float max_pred = -1e9f;
            float max_target = -1e9f;
            
            for (int c = 0; c < num_classes; ++c) {
                int idx = b * num_classes + c;
                if (pred_data[idx] > max_pred) {
                    max_pred = pred_data[idx];
                    pred_class = c;
                }
                if (target_data[idx] > max_target) {
                    max_target = target_data[idx];
                    target_class = c;
                }
            }
            
            if (pred_class == class_idx && target_class == class_idx) tp++;
            if (pred_class == class_idx && target_class != class_idx) fp++;
        }
        
        float precision_i = (tp + fp > 0) ? static_cast<float>(tp) / (tp + fp) : 0.0f;
        total_precision += precision_i;
    }
    
    return total_precision / num_classes;
}

float computeRecall(const Tensor& predictions, const Tensor& targets) {
    const auto& shape = predictions.shape();
    if (shape.size() < 2) return 0.0f;
    
    int batch_size = shape[0];
    int num_classes = shape[1];
    
    const float* pred_data = predictions.data();
    const float* target_data = targets.data();
    
    float total_recall = 0.0f;
    
    for (int class_idx = 0; class_idx < num_classes; ++class_idx) {
        int tp = 0, fn = 0;
        
        for (int b = 0; b < batch_size; ++b) {
            int pred_class = 0;
            int target_class = 0;
            float max_pred = -1e9f;
            float max_target = -1e9f;
            
            for (int c = 0; c < num_classes; ++c) {
                int idx = b * num_classes + c;
                if (pred_data[idx] > max_pred) {
                    max_pred = pred_data[idx];
                    pred_class = c;
                }
                if (target_data[idx] > max_target) {
                    max_target = target_data[idx];
                    target_class = c;
                }
            }
            
            if (pred_class == class_idx && target_class == class_idx) tp++;
            if (pred_class != class_idx && target_class == class_idx) fn++;
        }
        
        float recall_i = (tp + fn > 0) ? static_cast<float>(tp) / (tp + fn) : 0.0f;
        total_recall += recall_i;
    }
    
    return total_recall / num_classes;
}

float computeF1Score(const Tensor& predictions, const Tensor& targets) {
    float precision = computePrecision(predictions, targets);
    float recall = computeRecall(predictions, targets);
    
    if (precision + recall < 1e-6f) {
        return 0.0f;
    }
    
    return 2.0f * (precision * recall) / (precision + recall);
}

std::vector<std::vector<int>> computeConfusionMatrix(const Tensor& predictions, const Tensor& targets) {
    const auto& shape = predictions.shape();
    if (shape.size() < 2) {
        return {};
    }
    
    int batch_size = shape[0];
    int num_classes = shape[1];
    
    std::vector<std::vector<int>> cm(num_classes, std::vector<int>(num_classes, 0));
    
    const float* pred_data = predictions.data();
    const float* target_data = targets.data();
    
    for (int b = 0; b < batch_size; ++b) {
        int pred_class = 0;
        int target_class = 0;
        float max_pred = -1e9f;
        float max_target = -1e9f;
        
        for (int c = 0; c < num_classes; ++c) {
            int idx = b * num_classes + c;
            if (pred_data[idx] > max_pred) {
                max_pred = pred_data[idx];
                pred_class = c;
            }
            if (target_data[idx] > max_target) {
                max_target = target_data[idx];
                target_class = c;
            }
        }
        
        cm[target_class][pred_class]++;
    }
    
    return cm;
}

// Class implementations for compatibility
float Metrics::accuracy(const std::vector<int>& predictions, 
                       const std::vector<int>& targets) {
    if (predictions.empty() || targets.empty() || predictions.size() != targets.size()) {
        return 0.0f;
    }
    
    int correct = 0;
    for (size_t i = 0; i < predictions.size(); ++i) {
        if (predictions[i] == targets[i]) {
            correct++;
        }
    }
    
    return static_cast<float>(correct) / predictions.size();
}

float Metrics::precision(const std::vector<int>& predictions, 
                        const std::vector<int>& targets) {
    if (predictions.empty() || targets.empty() || predictions.size() != targets.size()) {
        return 0.0f;
    }
    
    return accuracy(predictions, targets);
}

float Metrics::recall(const std::vector<int>& predictions, 
                     const std::vector<int>& targets) {
    if (predictions.empty() || targets.empty() || predictions.size() != targets.size()) {
        return 0.0f;
    }
    
    return accuracy(predictions, targets);
}

float Metrics::f1Score(const std::vector<int>& predictions, 
                      const std::vector<int>& targets) {
    if (predictions.empty() || targets.empty() || predictions.size() != targets.size()) {
        return 0.0f;
    }
    
    return accuracy(predictions, targets);
}

} // namespace btd
