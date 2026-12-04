#include "nn/model_checkpoint.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace btd {
namespace {

constexpr const char* kMagic = "BTD_MODEL_CHECKPOINT";
constexpr unsigned int kFormatVersion = 1;
constexpr const char* kArchitecture = "brain_tumor_cnn_v1";
constexpr size_t kMaxClasses = 1024;
constexpr size_t kMaxParameters = 1024;
constexpr size_t kMaxDimension = 1000000;
constexpr size_t kMaxTensorElements = 100000000;
std::atomic<unsigned long long> gTemporaryFileCounter{0};

struct SavedTensor {
    std::vector<size_t> shape;
    std::vector<float> values;
};

struct ParsedCheckpoint {
    ModelCheckpointMetadata metadata;
    std::vector<SavedTensor> parameters;
};

size_t checkedTensorSize(const std::vector<size_t>& shape) {
    if (shape.empty()) {
        throw std::runtime_error("Checkpoint contains a tensor with an empty shape");
    }

    size_t size = 1;
    for (size_t dimension : shape) {
        if (dimension == 0 || dimension > kMaxDimension ||
            size > kMaxTensorElements / dimension) {
            throw std::runtime_error("Checkpoint tensor dimensions are invalid or too large");
        }
        size *= dimension;
    }
    return size;
}

void validateMetadata(const ModelCheckpointMetadata& metadata) {
    if (metadata.architecture != kArchitecture) {
        throw std::invalid_argument("Unsupported model architecture in checkpoint metadata");
    }
    if (metadata.inputChannels != 3 || metadata.inputHeight != 32 ||
        metadata.inputWidth != 32) {
        throw std::invalid_argument("Checkpoint input shape must be 3x32x32");
    }
    if (metadata.classNames.empty() || metadata.classNames.size() > kMaxClasses) {
        throw std::invalid_argument("Checkpoint must contain a supported class list");
    }

    std::unordered_set<std::string> uniqueClasses;
    for (const std::string& className : metadata.classNames) {
        if (className.empty() || !uniqueClasses.insert(className).second) {
            throw std::invalid_argument("Checkpoint class names must be non-empty and unique");
        }
    }
}

ParsedCheckpoint readCheckpoint(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open model checkpoint: " + path);
    }

    std::string magic;
    unsigned int version = 0;
    if (!(input >> magic >> version) || magic != kMagic) {
        throw std::runtime_error("Invalid model checkpoint header: " + path);
    }
    if (version != kFormatVersion) {
        throw std::runtime_error("Unsupported model checkpoint version: " +
                                 std::to_string(version));
    }

    ParsedCheckpoint checkpoint;
    std::string field;
    if (!(input >> field >> checkpoint.metadata.architecture) || field != "architecture") {
        throw std::runtime_error("Invalid architecture record in checkpoint: " + path);
    }
    if (!(input >> field >> checkpoint.metadata.inputChannels
          >> checkpoint.metadata.inputHeight >> checkpoint.metadata.inputWidth) ||
        field != "input") {
        throw std::runtime_error("Invalid input shape record in checkpoint: " + path);
    }

    size_t classCount = 0;
    if (!(input >> field >> classCount) || field != "classes" ||
        classCount == 0 || classCount > kMaxClasses) {
        throw std::runtime_error("Invalid class count in checkpoint: " + path);
    }
    checkpoint.metadata.classNames.reserve(classCount);
    for (size_t i = 0; i < classCount; ++i) {
        std::string className;
        if (!(input >> field >> std::quoted(className)) || field != "class") {
            throw std::runtime_error("Invalid class record in checkpoint: " + path);
        }
        checkpoint.metadata.classNames.push_back(std::move(className));
    }

    size_t parameterCount = 0;
    if (!(input >> field >> parameterCount) || field != "parameters" ||
        parameterCount == 0 || parameterCount > kMaxParameters) {
        throw std::runtime_error("Invalid parameter count in checkpoint: " + path);
    }

    checkpoint.parameters.reserve(parameterCount);
    size_t totalElements = 0;
    for (size_t parameterIndex = 0; parameterIndex < parameterCount; ++parameterIndex) {
        size_t storedIndex = 0;
        size_t dimensionCount = 0;
        if (!(input >> field >> storedIndex >> dimensionCount) ||
            field != "tensor" || storedIndex != parameterIndex ||
            dimensionCount == 0 || dimensionCount > 16) {
            throw std::runtime_error("Invalid parameter tensor header in checkpoint: " + path);
        }

        SavedTensor tensor;
        tensor.shape.resize(dimensionCount);
        for (size_t& dimension : tensor.shape) {
            if (!(input >> dimension)) {
                throw std::runtime_error("Truncated tensor shape in checkpoint: " + path);
            }
        }

        const size_t tensorSize = checkedTensorSize(tensor.shape);
        if (totalElements > kMaxTensorElements - tensorSize) {
            throw std::runtime_error("Checkpoint parameter data exceeds supported size");
        }
        totalElements += tensorSize;
        if (!(input >> field) || field != "values") {
            throw std::runtime_error("Missing tensor values in checkpoint: " + path);
        }

        tensor.values.resize(tensorSize);
        for (float& value : tensor.values) {
            if (!(input >> value) || !std::isfinite(value)) {
                throw std::runtime_error("Invalid or truncated tensor value in checkpoint: " + path);
            }
        }
        checkpoint.parameters.push_back(std::move(tensor));
    }

    std::string extra;
    if (input >> extra) {
        throw std::runtime_error("Unexpected trailing data in model checkpoint: " + path);
    }
    if (!input.eof()) {
        throw std::runtime_error("Failed while reading model checkpoint: " + path);
    }

    validateMetadata(checkpoint.metadata);
    return checkpoint;
}

void validateModelParameters(const std::vector<Tensor*>& modelParameters,
                            const std::vector<SavedTensor>& savedParameters) {
    if (modelParameters.size() != savedParameters.size()) {
        throw std::invalid_argument("Checkpoint parameter count does not match model");
    }

    for (size_t i = 0; i < modelParameters.size(); ++i) {
        if (modelParameters[i] == nullptr ||
            modelParameters[i]->shape() != savedParameters[i].shape) {
            throw std::invalid_argument(
                "Checkpoint parameter shape does not match model at index " +
                std::to_string(i));
        }
    }
}

} // namespace

ModelCheckpointMetadata readModelCheckpointMetadata(const std::string& path) {
    return readCheckpoint(path).metadata;
}

void saveModelCheckpoint(const std::string& path,
                         Sequential& model,
                         const ModelCheckpointMetadata& metadata) {
    validateMetadata(metadata);

    const std::vector<Tensor*> parameters = model.getParameters();
    if (parameters.empty() || parameters.size() > kMaxParameters) {
        throw std::invalid_argument("Model has no parameters or too many parameters to checkpoint");
    }
    for (size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i] == nullptr ||
            checkedTensorSize(parameters[i]->shape()) != parameters[i]->size()) {
            throw std::invalid_argument("Model contains an invalid parameter tensor");
        }
        for (size_t valueIndex = 0; valueIndex < parameters[i]->size(); ++valueIndex) {
            if (!std::isfinite(parameters[i]->data()[valueIndex])) {
                throw std::invalid_argument("Model parameters must be finite to save a checkpoint");
            }
        }
    }

    const std::filesystem::path destination(path);
    const std::filesystem::path parent =
        destination.has_parent_path() ? destination.parent_path() : std::filesystem::path(".");
    std::filesystem::create_directories(parent);
    const auto suffix = std::to_string(gTemporaryFileCounter.fetch_add(1)) + "." +
                        std::to_string(std::filesystem::file_time_type::clock::now()
                                           .time_since_epoch().count());
    std::filesystem::path temporaryPath = destination;
    temporaryPath += ".tmp." + suffix;

    try {
        {
            std::ofstream output(temporaryPath, std::ios::out | std::ios::trunc);
            if (!output) {
                throw std::runtime_error("Cannot create temporary checkpoint: " +
                                         temporaryPath.string());
            }

            output << kMagic << ' ' << kFormatVersion << '\n'
                   << "architecture " << metadata.architecture << '\n'
                   << "input " << metadata.inputChannels << ' '
                   << metadata.inputHeight << ' ' << metadata.inputWidth << '\n'
                   << "classes " << metadata.classNames.size() << '\n';
            for (const std::string& className : metadata.classNames) {
                output << "class " << std::quoted(className) << '\n';
            }
            output << "parameters " << parameters.size() << '\n'
                   << std::setprecision(std::numeric_limits<float>::max_digits10);

            for (size_t parameterIndex = 0; parameterIndex < parameters.size(); ++parameterIndex) {
                const Tensor& parameter = *parameters[parameterIndex];
                output << "tensor " << parameterIndex << ' ' << parameter.shape().size();
                for (size_t dimension : parameter.shape()) {
                    output << ' ' << dimension;
                }
                output << "\nvalues";
                for (size_t i = 0; i < parameter.size(); ++i) {
                    output << ' ' << parameter.data()[i];
                }
                output << '\n';
            }

            output.flush();
            if (!output) {
                throw std::runtime_error("Failed writing model checkpoint: " + path);
            }
        }

        std::error_code error;
        std::filesystem::rename(temporaryPath, destination, error);
        if (error) {
            throw std::runtime_error("Cannot atomically replace model checkpoint " + path +
                                     ": " + error.message());
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporaryPath, ignored);
        throw;
    }
}

ModelCheckpointMetadata loadModelCheckpoint(
    const std::string& path,
    Sequential& model,
    const std::vector<std::string>& expectedClassNames) {
    ParsedCheckpoint checkpoint = readCheckpoint(path);
    if (!expectedClassNames.empty() &&
        checkpoint.metadata.classNames != expectedClassNames) {
        throw std::invalid_argument("Checkpoint class order does not match the requested dataset");
    }

    std::vector<Tensor*> parameters = model.getParameters();
    validateModelParameters(parameters, checkpoint.parameters);

    for (size_t i = 0; i < parameters.size(); ++i) {
        std::copy(checkpoint.parameters[i].values.begin(),
                  checkpoint.parameters[i].values.end(), parameters[i]->data());
    }
    return checkpoint.metadata;
}

} // namespace btd
