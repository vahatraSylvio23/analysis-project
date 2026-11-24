#include <iostream>
#include "utils/logger.hpp"
#include "utils/config.hpp"
#include "nn/sequential.hpp"
#include "nn/conv2d.hpp"
#include "nn/relu.hpp"
#include "nn/maxpool2d.hpp"
#include "nn/flatten.hpp"
#include "nn/linear.hpp"
#include "nn/softmax.hpp"
#include "loss/cross_entropy.hpp"
#include "optim/sgd.hpp"
#include "training/trainer.hpp"
#include "data/dataset.hpp"

using namespace btd;

int main(int /* argc */, char* /* argv */[]) {
    try {
        Logger::info("=== Brain Tumor Detection - Evaluation Mode ===");
        Logger::info("Project: " + std::string(Config::PROJECT_NAME));
        Logger::info("Version: " + std::string(Config::VERSION));
        
        // Create model
        Logger::info("Creating CNN model...");
        Sequential model;
        model.addLayer(std::make_shared<Conv2D>(3, 32, 3, 1, 1));
        model.addLayer(std::make_shared<ReLU>());
        model.addLayer(std::make_shared<MaxPool2D>(2, 2));
        
        model.addLayer(std::make_shared<Conv2D>(32, 64, 3, 1, 1));
        model.addLayer(std::make_shared<ReLU>());
        model.addLayer(std::make_shared<MaxPool2D>(2, 2));
        
        model.addLayer(std::make_shared<Flatten>());
        model.addLayer(std::make_shared<Linear>(64 * 8 * 8, 128));
        model.addLayer(std::make_shared<ReLU>());
        model.addLayer(std::make_shared<Linear>(128, 10));
        model.addLayer(std::make_shared<Softmax>());
        
        Logger::info("Model created successfully");
        
        // Create loss function and optimizer (not used for evaluation, but needed for trainer)
        CrossEntropyLoss loss_fn;
        SGD optimizer(0.001f);
        
        // Create trainer
        Trainer trainer(&model, &loss_fn, &optimizer);
        
        // Create test dataset
        Logger::info("Creating synthetic test dataset...");
        Dataset test_set(200, 10);
        
        // Evaluate
        Logger::info("\n=== Evaluating Model ===");
        int batch_size = 32;
        auto test_batches = test_set.getAllBatches(batch_size);
        
        TrainingMetrics metrics = trainer.evaluate(test_batches);
        
        Logger::info("Test Results:");
        Logger::info("  Loss: " + std::to_string(metrics.loss));
        Logger::info("  Accuracy: " + std::to_string(metrics.accuracy));
        Logger::info("  Precision: " + std::to_string(metrics.precision));
        Logger::info("  Recall: " + std::to_string(metrics.recall));
        Logger::info("  F1-Score: " + std::to_string(metrics.f1_score));
        
        Logger::info("\nEvaluation completed successfully!");
        
        return 0;
    } catch (const std::exception& e) {
        Logger::error(std::string("Evaluation failed: ") + e.what());
        return 1;
    }
}
