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
        Logger::info("=== Brain Tumor Detection - Training Mode ===");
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
        
        // Create loss function and optimizer
        Logger::info("Creating loss function and optimizer...");
        CrossEntropyLoss loss_fn;
        SGD optimizer(0.001f);
        
        // Create trainer
        Trainer trainer(&model, &loss_fn, &optimizer);
        
        // Create dataset
        Logger::info("Creating synthetic dataset...");
        Dataset dataset(1000, 10);
        auto [train_set, val_set, test_set] = dataset.splitInto(0.7f, 0.15f);
        
        Logger::info("Dataset created: train=" + std::to_string(train_set.getSize()) + 
                    " val=" + std::to_string(val_set.getSize()) + 
                    " test=" + std::to_string(test_set.getSize()));
        
        // Training loop
        Logger::info("\n=== Starting Training ===");
        int epochs = 5;
        int batch_size = 32;
        
        for (int epoch = 0; epoch < epochs; ++epoch) {
            auto train_batches = train_set.getAllBatches(batch_size);
            auto val_batches = val_set.getAllBatches(batch_size);
            
            float train_loss = trainer.trainEpoch(train_batches);
            TrainingMetrics val_metrics = trainer.evaluate(val_batches);
            
            Logger::info("Epoch " + std::to_string(epoch + 1) + "/" + std::to_string(epochs) +
                        " | Train Loss: " + std::to_string(train_loss) +
                        " | Val Loss: " + std::to_string(val_metrics.loss) +
                        " | Val Acc: " + std::to_string(val_metrics.accuracy));
        }
        
        // Final evaluation on test set
        Logger::info("\n=== Final Evaluation on Test Set ===");
        auto test_batches = test_set.getAllBatches(batch_size);
        TrainingMetrics test_metrics = trainer.evaluate(test_batches);
        
        Logger::info("Test Loss: " + std::to_string(test_metrics.loss));
        Logger::info("Test Accuracy: " + std::to_string(test_metrics.accuracy));
        Logger::info("Test Precision: " + std::to_string(test_metrics.precision));
        Logger::info("Test Recall: " + std::to_string(test_metrics.recall));
        Logger::info("Test F1-Score: " + std::to_string(test_metrics.f1_score));
        
        Logger::info("\nTraining completed successfully!");
        
        return 0;
    } catch (const std::exception& e) {
        Logger::error(std::string("Training failed: ") + e.what());
        return 1;
    }
}
