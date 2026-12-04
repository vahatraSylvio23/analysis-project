#ifndef BTD_MODEL_CHECKPOINT_HPP
#define BTD_MODEL_CHECKPOINT_HPP

#include "nn/sequential.hpp"

#include <string>
#include <vector>

namespace btd {

struct ModelCheckpointMetadata {
    std::string architecture;
    size_t inputChannels = 0;
    size_t inputHeight = 0;
    size_t inputWidth = 0;
    std::vector<std::string> classNames;
};

/**
 * @brief Read checkpoint metadata without constructing a model.
 */
ModelCheckpointMetadata readModelCheckpointMetadata(const std::string& path);

/**
 * @brief Save all model parameters and metadata using atomic file replacement.
 */
void saveModelCheckpoint(const std::string& path,
                         Sequential& model,
                         const ModelCheckpointMetadata& metadata);

/**
 * @brief Validate a checkpoint and load its parameters into a matching model.
 * @return The metadata stored in the checkpoint.
 */
ModelCheckpointMetadata loadModelCheckpoint(
    const std::string& path,
    Sequential& model,
    const std::vector<std::string>& expectedClassNames = {});

} // namespace btd

#endif // BTD_MODEL_CHECKPOINT_HPP
