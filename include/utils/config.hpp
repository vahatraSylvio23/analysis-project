#ifndef BTD_CONFIG_HPP
#define BTD_CONFIG_HPP

#include <string>

namespace btd {

/**
 * @brief Global configuration for the Brain Tumor Detection project
 */
class Config {
public:
    // Project information
    static constexpr const char* PROJECT_NAME = "Brain Tumor Detection";
    static constexpr const char* VERSION = "1.0.0";
    
    // Default hyperparameters (to be configured)
    static constexpr int BATCH_SIZE = 32;
    static constexpr int EPOCHS = 50;
    static constexpr float LEARNING_RATE = 0.001f;
    static constexpr float MOMENTUM = 0.9f;
    
    // Data configuration
    static constexpr int IMAGE_WIDTH = 128;
    static constexpr int IMAGE_HEIGHT = 128;
    static constexpr int IMAGE_CHANNELS = 3;
    
    // Dataset paths
    static const std::string DATASET_ROOT;
    static const std::string MODEL_DIR;
    static const std::string LOG_DIR;
};

} // namespace btd

#endif // BTD_CONFIG_HPP
