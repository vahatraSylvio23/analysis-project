#include "data/dataset.hpp"
#include "loss/cross_entropy.hpp"
#include "nn/brain_tumor_model.hpp"
#include "nn/model_checkpoint.hpp"
#include "optim/sgd.hpp"
#include "training/metrics.hpp"
#include "training/trainer.hpp"
#include "utils/logger.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace btd;
namespace fs = std::filesystem;

namespace {

fs::path findPath(const std::vector<fs::path>& candidates, bool directory) {
    for (const fs::path& candidate : candidates) {
        if (directory ? fs::is_directory(candidate) : fs::is_regular_file(candidate)) {
            return fs::absolute(candidate);
        }
    }
    throw std::runtime_error(
        std::string(directory ? "Directory not found: " : "File not found: ") +
        candidates.front().string());
}

std::string jsonString(const std::string& value) {
    std::string escaped = "\"";
    for (char character : value) {
        switch (character) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default: escaped += character; break;
        }
    }
    escaped += '"';
    return escaped;
}

void exportResults(const fs::path& path,
                   const TrainingMetrics& metrics,
                   const std::vector<std::string>& classNames,
                   const std::vector<std::vector<int>>& confusionMatrix) {
    if (confusionMatrix.size() != classNames.size()) {
        throw std::runtime_error("Confusion matrix class count does not match checkpoint");
    }

    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Cannot open evaluation results for writing: " +
                                 path.string());
    }

    output << std::fixed << std::setprecision(6)
           << "{\n  \"metrics\": {\n"
           << "    \"loss\": " << metrics.loss << ",\n"
           << "    \"accuracy\": " << metrics.accuracy << ",\n"
           << "    \"precision\": " << metrics.precision << ",\n"
           << "    \"recall\": " << metrics.recall << ",\n"
           << "    \"f1_score\": " << metrics.f1_score << "\n"
           << "  },\n  \"classes\": [";
    for (size_t i = 0; i < classNames.size(); ++i) {
        output << (i == 0 ? "" : ", ") << jsonString(classNames[i]);
    }
    output << "],\n  \"confusion_matrix\": [\n";
    for (size_t row = 0; row < confusionMatrix.size(); ++row) {
        if (confusionMatrix[row].size() != classNames.size()) {
            throw std::runtime_error("Confusion matrix is not square");
        }
        output << "    [";
        for (size_t column = 0; column < confusionMatrix[row].size(); ++column) {
            output << (column == 0 ? "" : ", ") << confusionMatrix[row][column];
        }
        output << ']' << (row + 1 == confusionMatrix.size() ? "\n" : ",\n");
    }
    output << "  ]\n}\n";
    if (!output) {
        throw std::runtime_error("Failed writing evaluation results: " + path.string());
    }
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc > 4) {
            throw std::invalid_argument(
                "Usage: evaluate [checkpoint_path] [test_directory] [results_json]");
        }
        const fs::path checkpointPath = findPath(
            argc > 1 ? std::vector<fs::path>{argv[1]}
                     : std::vector<fs::path>{"models/checkpoints/best_model.bin",
                                              "../models/checkpoints/best_model.bin"},
            false);
        const fs::path testPath = findPath(
            argc > 2 ? std::vector<fs::path>{argv[2]}
                     : std::vector<fs::path>{"archive/Testing", "../archive/Testing"},
            true);

        const ModelCheckpointMetadata metadata =
            readModelCheckpointMetadata(checkpointPath.string());
        Dataset testSet(testPath.string());
        if (testSet.getSize() == 0) {
            throw std::runtime_error("Test dataset contains no images");
        }
        if (testSet.getClassNames() != metadata.classNames) {
            throw std::invalid_argument(
                "Test dataset class names/order do not match the checkpoint");
        }

        Sequential model = buildBrainTumorModel(metadata.classNames.size());
        loadModelCheckpoint(checkpointPath.string(), model, testSet.getClassNames());
        CrossEntropyLoss loss;
        SGD optimizer(0.001f);
        Trainer trainer(&model, &loss, &optimizer);

        constexpr int batchSize = 32;
        const auto batches = testSet.getAllBatches(batchSize);
        if (batches.empty()) {
            throw std::runtime_error("No test batches could be created");
        }
        const TrainingMetrics metrics = trainer.evaluate(batches);

        Tensor allPredictions({testSet.getSize(), metadata.classNames.size()});
        Tensor allTargets({testSet.getSize(), metadata.classNames.size()});
        size_t offset = 0;
        for (const auto& batch : batches) {
            const Tensor predictions = model.forward(batch.first);
            const size_t batchSamples = batch.second.shape().front();
            const size_t batchValues = batchSamples * metadata.classNames.size();
            std::copy(predictions.data(), predictions.data() + batchValues,
                      allPredictions.data() + offset * metadata.classNames.size());
            std::copy(batch.second.data(), batch.second.data() + batchValues,
                      allTargets.data() + offset * metadata.classNames.size());
            offset += batchSamples;
        }
        if (offset != testSet.getSize()) {
            throw std::runtime_error("Evaluation did not process every test sample");
        }
        const auto confusionMatrix = computeConfusionMatrix(allPredictions, allTargets);

        const fs::path resultsPath =
            argc > 3 ? fs::path(argv[3])
                     : checkpointPath.parent_path().parent_path() / "results" /
                           "evaluation_results.json";
        exportResults(resultsPath, metrics, metadata.classNames, confusionMatrix);
        Logger::info("Evaluated " + std::to_string(testSet.getSize()) +
                     " test images using " + checkpointPath.string());
        Logger::info("Loss: " + std::to_string(metrics.loss) +
                     " | Accuracy: " + std::to_string(metrics.accuracy) +
                     " | Precision: " + std::to_string(metrics.precision) +
                     " | Recall: " + std::to_string(metrics.recall) +
                     " | F1: " + std::to_string(metrics.f1_score));
        Logger::info("Results written to: " + resultsPath.string());
        return 0;
    } catch (const std::exception& error) {
        Logger::error(std::string("Evaluation failed: ") + error.what());
        return 1;
    }
}
