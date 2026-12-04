#include "data/image_loader.hpp"
#include "data/image_preprocessor.hpp"
#include "nn/brain_tumor_model.hpp"
#include "nn/model_checkpoint.hpp"
#include "utils/logger.hpp"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace btd;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    try {
        if (argc < 2 || argc > 3) {
            throw std::invalid_argument(
                "Usage: predict <image_path> [checkpoint_path]");
        }

        const fs::path imagePath(argv[1]);
        fs::path checkpointPath =
            argc == 3 ? fs::path(argv[2])
                      : fs::path("models/checkpoints/best_model.bin");
        if (argc == 2 && !fs::is_regular_file(checkpointPath) &&
            fs::is_regular_file("../models/checkpoints/best_model.bin")) {
            checkpointPath = "../models/checkpoints/best_model.bin";
        }
        if (!fs::is_regular_file(imagePath)) {
            throw std::runtime_error("Image file not found: " + imagePath.string());
        }
        if (!fs::is_regular_file(checkpointPath)) {
            throw std::runtime_error("Model checkpoint not found: " +
                                     checkpointPath.string());
        }

        const ModelCheckpointMetadata metadata =
            readModelCheckpointMetadata(checkpointPath.string());
        Sequential model = buildBrainTumorModel(metadata.classNames.size());
        loadModelCheckpoint(checkpointPath.string(), model);

        const Tensor image = ImagePreprocessor::resize(
            ImageLoader::loadImage(imagePath.string()),
            static_cast<int>(metadata.inputHeight),
            static_cast<int>(metadata.inputWidth));
        if (image.shape().size() != 3 || image.shape()[2] != metadata.inputChannels) {
            throw std::invalid_argument(
                "Input image must decode to three-channel RGB data");
        }

        Tensor input({1, metadata.inputChannels, metadata.inputHeight,
                      metadata.inputWidth});
        for (size_t y = 0; y < metadata.inputHeight; ++y) {
            for (size_t x = 0; x < metadata.inputWidth; ++x) {
                for (size_t channel = 0; channel < metadata.inputChannels; ++channel) {
                    const size_t sourceIndex =
                        (y * metadata.inputWidth + x) * metadata.inputChannels + channel;
                    const size_t destinationIndex =
                        channel * metadata.inputHeight * metadata.inputWidth +
                        y * metadata.inputWidth + x;
                    input.data()[destinationIndex] = image.data()[sourceIndex];
                }
            }
        }

        const Tensor probabilities = model.forward(input);
        if (probabilities.size() != metadata.classNames.size()) {
            throw std::runtime_error("Model output does not match checkpoint class count");
        }
        std::vector<size_t> ranking(metadata.classNames.size());
        std::iota(ranking.begin(), ranking.end(), 0);
        std::partial_sort(
            ranking.begin(), ranking.begin() + std::min<size_t>(5, ranking.size()),
            ranking.end(), [&probabilities](size_t left, size_t right) {
                return probabilities.data()[left] > probabilities.data()[right];
            });

        const size_t bestClass = ranking.front();
        std::cout << std::fixed << std::setprecision(2)
                  << "Prediction: " << metadata.classNames[bestClass]
                  << " (" << probabilities.data()[bestClass] * 100.0f << "%)\n"
                  << "Top predictions:\n";
        for (size_t rank = 0; rank < std::min<size_t>(5, ranking.size()); ++rank) {
            const size_t classIndex = ranking[rank];
            std::cout << "  " << rank + 1 << ". " << metadata.classNames[classIndex]
                      << ": " << probabilities.data()[classIndex] * 100.0f << "%\n";
        }
        return 0;
    } catch (const std::exception& error) {
        Logger::error(std::string("Prediction failed: ") + error.what());
        return 1;
    }
}
