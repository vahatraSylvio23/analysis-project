#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <map>
#include <memory>
#include <limits>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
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
namespace fs = std::filesystem;

namespace {

fs::path resolvePath(const std::vector<fs::path>& candidates, bool directory) {
    for (const fs::path& candidate : candidates) {
        if (directory ? fs::is_directory(candidate) : fs::is_regular_file(candidate)) {
            return fs::absolute(candidate);
        }
    }

    throw std::runtime_error(
        std::string(directory ? "Directory not found: " : "File not found: ") +
        candidates.front().string());
}

std::vector<std::pair<Tensor, Tensor>> makeShuffledBatches(
    Dataset& dataset, int batchSize, std::mt19937& generator) {
    if (batchSize <= 0) {
        throw std::invalid_argument("Batch size must be positive");
    }

    std::vector<int> indices(dataset.getSize());
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), generator);

    std::vector<std::pair<Tensor, Tensor>> batches;
    for (size_t start = 0; start < indices.size(); start += static_cast<size_t>(batchSize)) {
        const size_t end = std::min(start + static_cast<size_t>(batchSize), indices.size());
        std::vector<int> batchIndices(indices.begin() + start, indices.begin() + end);
        batches.push_back(dataset.getBatch(batchIndices));
    }
    return batches;
}

void logMetrics(const std::string& label, const TrainingMetrics& metrics) {
    Logger::info(label + " | Loss: " + std::to_string(metrics.loss) +
                 " | Accuracy: " + std::to_string(metrics.accuracy) +
                 " | Precision: " + std::to_string(metrics.precision) +
                 " | Recall: " + std::to_string(metrics.recall) +
                 " | F1: " + std::to_string(metrics.f1_score));
}

} // namespace

/**
 * @brief Simple JSON parser for config file (minimal, no external deps)
 */
struct JsonConfig {
    float learning_rate = 0.001f;
    int batch_size = 32;
    int epochs = 20;
    int input_channels = 3;
    int num_classes = 10;
    std::vector<std::map<std::string, std::string>> layers;
    
    static JsonConfig loadFromFile(const std::string& filepath) {
        JsonConfig cfg;
        std::ifstream file(filepath);
        if (!file.is_open()) {
            Logger::warning("Config file not found, using defaults");
            return cfg;
        }
        
        std::string content((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
        
        // Parse hyperparameters (simple regex-like search)
        if (content.find("\"learning_rate\":") != std::string::npos) {
            size_t pos = content.find("\"learning_rate\":");
            size_t num_start = content.find_first_of("0123456789", pos);
            size_t num_end = content.find_first_not_of("0123456789.", num_start);
            std::string lr_str = content.substr(num_start, num_end - num_start);
            cfg.learning_rate = std::stof(lr_str);
        }
        if (content.find("\"batch_size\":") != std::string::npos) {
            size_t pos = content.find("\"batch_size\":");
            size_t num_start = content.find_first_of("0123456789", pos);
            size_t num_end = content.find_first_not_of("0123456789", num_start);
            cfg.batch_size = std::stoi(content.substr(num_start, num_end - num_start));
        }
        if (content.find("\"epochs\":") != std::string::npos) {
            size_t pos = content.find("\"epochs\":");
            size_t num_start = content.find_first_of("0123456789", pos);
            size_t num_end = content.find_first_not_of("0123456789", num_start);
            cfg.epochs = std::stoi(content.substr(num_start, num_end - num_start));
        }
        if (content.find("\"num_classes\":") != std::string::npos) {
            size_t pos = content.find("\"num_classes\":");
            size_t num_start = content.find_first_of("0123456789", pos);
            size_t num_end = content.find_first_not_of("0123456789", num_start);
            cfg.num_classes = std::stoi(content.substr(num_start, num_end - num_start));
        }
        
        Logger::info("Config loaded: lr=" + std::to_string(cfg.learning_rate) +
                    " batch=" + std::to_string(cfg.batch_size) +
                    " epochs=" + std::to_string(cfg.epochs));
        
        return cfg;
    }
};

/**
 * @brief Build Sequential model from config architecture
 */
Sequential buildModelFromConfig(const JsonConfig& cfg) {
    Sequential model;
    int in_channels = cfg.input_channels;
    
    // Hardcoded architecture matching cnn_config.json for now
    // TODO: Dynamic parsing from architecture array
    model.addLayer(std::make_shared<Conv2D>(in_channels, 32, 3, 1, 1));
    model.addLayer(std::make_shared<ReLU>());
    model.addLayer(std::make_shared<MaxPool2D>(2, 2));
    
    model.addLayer(std::make_shared<Conv2D>(32, 64, 3, 1, 1));
    model.addLayer(std::make_shared<ReLU>());
    model.addLayer(std::make_shared<MaxPool2D>(2, 2));
    
    model.addLayer(std::make_shared<Flatten>());
    model.addLayer(std::make_shared<Linear>(64 * 8 * 8, 128));
    model.addLayer(std::make_shared<ReLU>());
    model.addLayer(std::make_shared<Linear>(128, cfg.num_classes));
    model.addLayer(std::make_shared<Softmax>());
    
    return model;
}

int main(int argc, char* argv[]) {
    try {
        if (argc > 4) {
            throw std::invalid_argument(
                "Usage: train [config_path] [training_directory] [testing_directory]");
        }

        Logger::info("=== Brain Tumor Detection - Real Dataset Training ===");
        Logger::info("Project: " + std::string(Config::PROJECT_NAME));
        Logger::info("Version: " + std::string(Config::VERSION));
        
        // 1. Load configuration
        Logger::info("\n1️⃣  Loading configuration from JSON...");
        const std::vector<fs::path> configCandidates =
            argc > 1
                ? std::vector<fs::path>{argv[1]}
                : std::vector<fs::path>{"models/configs/cnn_config.json",
                                         "../models/configs/cnn_config.json"};
        const fs::path configPath = resolvePath(configCandidates, false);
        Logger::info("Config path: " + configPath.string());
        JsonConfig cfg = JsonConfig::loadFromFile(configPath.string());
        if (cfg.batch_size <= 0 || cfg.epochs <= 0 ||
            !std::isfinite(cfg.learning_rate) || cfg.learning_rate <= 0.0f) {
            throw std::invalid_argument(
                "Configured learning_rate, batch_size, and epochs must be positive");
        }

        // 2. Load real training and held-out testing datasets
        Logger::info("\n2️⃣  Loading image datasets...");
        const std::vector<fs::path> trainingCandidates =
            argc > 2
                ? std::vector<fs::path>{argv[2]}
                : std::vector<fs::path>{"archive/Training", "../archive/Training"};
        const std::vector<fs::path> testingCandidates =
            argc > 3
                ? std::vector<fs::path>{argv[3]}
                : std::vector<fs::path>{"archive/Testing", "../archive/Testing"};

        const fs::path trainingPath = resolvePath(trainingCandidates, true);
        const fs::path testingPath = resolvePath(testingCandidates, true);
        Logger::info("Training directory: " + trainingPath.string());
        Logger::info("Testing directory: " + testingPath.string());

        Dataset fullTrainingSet(trainingPath.string());
        Dataset testSet(testingPath.string());
        if (fullTrainingSet.getSize() == 0 || testSet.getSize() == 0) {
            throw std::runtime_error("Training and testing datasets must both contain images");
        }

        const size_t numClasses = fullTrainingSet.getLabels().front().size();
        if (numClasses == 0 || testSet.getLabels().front().size() != numClasses) {
            throw std::runtime_error("Training and testing class counts do not match");
        }
        cfg.num_classes = static_cast<int>(numClasses);
        Logger::info("Loaded " + std::to_string(fullTrainingSet.getSize()) +
                     " training images and " + std::to_string(testSet.getSize()) +
                     " testing images across " + std::to_string(numClasses) + " classes");

        auto split = fullTrainingSet.splitInto(0.85f, 0.15f);
        Dataset trainSet = std::move(std::get<0>(split));
        Dataset validationSet = std::move(std::get<1>(split));
        if (trainSet.getSize() == 0 || validationSet.getSize() == 0) {
            throw std::runtime_error("Training split must contain training and validation images");
        }

        const auto validationBatches = validationSet.getAllBatches(cfg.batch_size);
        const auto testBatches = testSet.getAllBatches(cfg.batch_size);
        Logger::info("Split training data: train=" + std::to_string(trainSet.getSize()) +
                     " validation=" + std::to_string(validationSet.getSize()));

        // 3. Build the configured model with the dataset's class count
        Logger::info("\n3️⃣  Building model for the dataset...");
        Sequential model = buildModelFromConfig(cfg);
        Logger::info("Model created successfully (" +
                     std::to_string(model.getNumLayers()) + " layers, " +
                     std::to_string(cfg.num_classes) + " output classes)");
        
        // 4. Create loss, optimizer, and trainer
        Logger::info("\n4️⃣  Creating CrossEntropyLoss + SGD optimizer...");
        CrossEntropyLoss loss_fn;
        const float learning_rate = cfg.learning_rate;
        SGD optimizer(learning_rate);
        Logger::info("Loss function: CrossEntropyLoss | Optimizer: SGD (lr=" + 
                    std::to_string(learning_rate) + ")");
        
        // 4️⃣ CREATE TRAINER
        Logger::info("\n5️⃣  Creating Trainer...");
        Trainer trainer(&model, &loss_fn, &optimizer);
        Logger::info("Trainer initialized");

        // 5. Train with shuffled training batches and evaluate validation data
        Logger::info("\n6️⃣  Starting training for " + std::to_string(cfg.epochs) +
                     " epochs...");
        std::random_device randomDevice;
        std::mt19937 generator(randomDevice());
        float initialTrainLoss = 0.0f;
        float finalTrainLoss = 0.0f;
        float bestValidationLoss = std::numeric_limits<float>::max();
        int bestEpoch = 0;

        for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
            const auto trainingBatches =
                makeShuffledBatches(trainSet, cfg.batch_size, generator);
            const float trainLoss = trainer.trainEpoch(trainingBatches);
            const TrainingMetrics validationMetrics = trainer.evaluate(validationBatches);

            if (epoch == 0) {
                initialTrainLoss = trainLoss;
            }
            finalTrainLoss = trainLoss;
            if (validationMetrics.loss < bestValidationLoss) {
                bestValidationLoss = validationMetrics.loss;
                bestEpoch = epoch + 1;
            }

            Logger::info("Epoch " + std::to_string(epoch + 1) + "/" +
                         std::to_string(cfg.epochs) +
                         " | Train Loss: " + std::to_string(trainLoss));
            logMetrics("Validation", validationMetrics);
        }

        Logger::info("\nTraining summary: initial loss=" +
                     std::to_string(initialTrainLoss) +
                     " final loss=" + std::to_string(finalTrainLoss) +
                     " best validation loss=" + std::to_string(bestValidationLoss) +
                     " at epoch " + std::to_string(bestEpoch));
        Logger::warning(
            "The final test metrics are for the last epoch; checkpoint saving and "
            "best-epoch restoration are not implemented yet.");

        // 6. Evaluate the held-out test set once after training
        Logger::info("\n7️⃣  Final Evaluation on Test Set...");
        const TrainingMetrics testMetrics = trainer.evaluate(testBatches);
        logMetrics("Held-out test", testMetrics);
        
        return 0;
    } catch (const std::exception& e) {
        Logger::error(std::string("Training failed: ") + e.what());
        return 1;
    }
}
