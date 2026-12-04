#include "nn/brain_tumor_model.hpp"
#include "nn/linear.hpp"
#include "nn/model_checkpoint.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    const auto uniqueSuffix =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path checkpointPath =
        std::filesystem::temp_directory_path() /
        ("btd_model_checkpoint_test_" + std::to_string(uniqueSuffix) + ".ckpt");

    try {
        btd::Sequential model = btd::buildBrainTumorModel(2);
        const btd::ModelCheckpointMetadata metadata{
            "brain_tumor_cnn_v1", 3, 32, 32, {"glioma", "notumor"}};

        const std::vector<btd::Tensor*> parametersBeforeSave = model.getParameters();
        std::vector<std::vector<float>> expectedParameters;
        expectedParameters.reserve(parametersBeforeSave.size());
        for (const btd::Tensor* parameter : parametersBeforeSave) {
            expectedParameters.emplace_back(parameter->data(),
                                            parameter->data() + parameter->size());
        }

        btd::saveModelCheckpoint(checkpointPath.string(), model, metadata);
        const btd::ModelCheckpointMetadata loadedMetadata =
            btd::readModelCheckpointMetadata(checkpointPath.string());
        check(loadedMetadata.classNames == metadata.classNames,
              "checkpoint must retain ordered class names");

        for (btd::Tensor* parameter : model.getParameters()) {
            parameter->fill(0.0f);
        }
        btd::loadModelCheckpoint(checkpointPath.string(), model, metadata.classNames);
        const std::vector<btd::Tensor*> restoredParameters = model.getParameters();
        check(restoredParameters.size() == expectedParameters.size(),
              "checkpoint must restore all parameters");
        for (size_t parameterIndex = 0; parameterIndex < restoredParameters.size();
             ++parameterIndex) {
            for (size_t valueIndex = 0;
                 valueIndex < expectedParameters[parameterIndex].size(); ++valueIndex) {
                check(restoredParameters[parameterIndex]->data()[valueIndex] ==
                          expectedParameters[parameterIndex][valueIndex],
                      "checkpoint round-trip changed a parameter");
            }
        }

        bool rejectedClassMismatch = false;
        try {
            btd::loadModelCheckpoint(checkpointPath.string(), model,
                                     {"notumor", "glioma"});
        } catch (const std::invalid_argument&) {
            rejectedClassMismatch = true;
        }
        check(rejectedClassMismatch,
              "checkpoint must reject a different class ordering");

        btd::Sequential incompatibleModel;
        incompatibleModel.addLayer(std::make_shared<btd::Linear>(1, 1));
        bool rejectedShapeMismatch = false;
        try {
            btd::loadModelCheckpoint(checkpointPath.string(), incompatibleModel);
        } catch (const std::invalid_argument&) {
            rejectedShapeMismatch = true;
        }
        check(rejectedShapeMismatch,
              "checkpoint must reject incompatible model parameter shapes");

        {
            std::ofstream corruptCheckpoint(checkpointPath, std::ios::app);
            corruptCheckpoint << "unexpected trailing data\n";
        }
        bool rejectedCorruptCheckpoint = false;
        try {
            btd::readModelCheckpointMetadata(checkpointPath.string());
        } catch (const std::runtime_error&) {
            rejectedCorruptCheckpoint = true;
        }
        check(rejectedCorruptCheckpoint,
              "checkpoint reader must reject unexpected trailing data");

        std::filesystem::remove(checkpointPath);
        std::cout << "[PASS] test_model_checkpoint" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::error_code ignored;
        std::filesystem::remove(checkpointPath, ignored);
        std::cerr << "[FAIL] test_model_checkpoint: " << error.what() << std::endl;
        return 1;
    }
}
