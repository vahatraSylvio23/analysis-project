#include "training/trainer.hpp"
#include "training/metrics.hpp"
#include <iostream>
#include <stdexcept>

namespace btd {

Trainer::Trainer(Sequential* model, CrossEntropyLoss* loss, SGD* optimizer)
    : mModel(model), mLoss(loss), mOptimizer(optimizer) {
}

float Trainer::trainEpoch(const std::vector<std::pair<Tensor, Tensor>>& batches) {
    if (!mModel || !mLoss || !mOptimizer) {
        throw std::runtime_error("Trainer: model, loss, or optimizer is null");
    }
    
    float total_loss = 0.0f;
    int batch_count = 0;
    
    for (const auto& [inputs, targets] : batches) {
        // Forward pass
        Tensor output = mModel->forward(inputs);
        Tensor loss_tensor = mLoss->forward(output, targets);
        
        // Backward pass
        Tensor grad = mLoss->backward(1.0f);
        mModel->backward(grad);
        
        // Parameter update: param -= lr * grad
        mOptimizer->step(mModel->getParameters(), mModel->getGradients());
        
        total_loss += loss_tensor.data()[0];
        batch_count++;
    }
    
    return batch_count > 0 ? total_loss / batch_count : 0.0f;
}

TrainingMetrics Trainer::evaluate(const std::vector<std::pair<Tensor, Tensor>>& batches) {
    if (!mModel || !mLoss) {
        throw std::runtime_error("Trainer: model or loss is null");
    }
    
    TrainingMetrics metrics;
    int batch_count = 0;
    
    for (const auto& [inputs, targets] : batches) {
        // Forward pass
        Tensor output = mModel->forward(inputs);
        Tensor loss_tensor = mLoss->forward(output, targets);
        
        metrics.loss += loss_tensor.data()[0];
        metrics.accuracy += computeAccuracy(output, targets);
        metrics.precision += computePrecision(output, targets);
        metrics.recall += computeRecall(output, targets);
        metrics.f1_score += computeF1Score(output, targets);
        
        batch_count++;
    }
    
    if (batch_count > 0) {
        metrics.loss /= batch_count;
        metrics.accuracy /= batch_count;
        metrics.precision /= batch_count;
        metrics.recall /= batch_count;
        metrics.f1_score /= batch_count;
    }
    
    return metrics;
}

} // namespace btd
