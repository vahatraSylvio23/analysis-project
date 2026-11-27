#include "training/trainer.hpp"
#include "training/metrics.hpp"
#include <algorithm>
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
    if (batches.empty()) {
        return metrics;
    }
    
    // Evaluation only: forward pass, NO backward and NO optimizer step.
    // Predictions and targets of all batches are collected first so that the
    // metrics are computed once on the whole set (a batch that misses some
    // classes would otherwise distort precision and recall).
    std::vector<float> allOutputs;
    std::vector<float> allTargets;
    size_t numSamples = 0;
    size_t numClasses = 0;
    float weightedLoss = 0.0f;
    
    for (const auto& [inputs, targets] : batches) {
        Tensor output = mModel->forward(inputs);
        
        if (output.ndim() != 2 || output.shape() != targets.shape()) {
            throw std::invalid_argument(
                "Trainer::evaluate: output and targets must both be [batch, classes]");
        }
        if (numClasses == 0) {
            numClasses = output.shape()[1];
        } else if (output.shape()[1] != numClasses) {
            throw std::invalid_argument("Trainer::evaluate: inconsistent number of classes");
        }
        
        Tensor loss_tensor = mLoss->forward(output, targets);
        const size_t batchSize = output.shape()[0];
        weightedLoss += loss_tensor.data()[0] * static_cast<float>(batchSize);
        
        allOutputs.insert(allOutputs.end(), output.data(), output.data() + output.size());
        allTargets.insert(allTargets.end(), targets.data(), targets.data() + targets.size());
        numSamples += batchSize;
    }
    
    if (numSamples == 0) {
        return metrics;
    }
    
    Tensor allPred({numSamples, numClasses});
    Tensor allTarget({numSamples, numClasses});
    std::copy(allOutputs.begin(), allOutputs.end(), allPred.data());
    std::copy(allTargets.begin(), allTargets.end(), allTarget.data());
    
    metrics.loss = weightedLoss / static_cast<float>(numSamples);
    metrics.accuracy = computeAccuracy(allPred, allTarget);
    metrics.precision = computePrecision(allPred, allTarget);
    metrics.recall = computeRecall(allPred, allTarget);
    metrics.f1_score = computeF1Score(allPred, allTarget);
    
    return metrics;
}

} // namespace btd
