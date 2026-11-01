#include <iostream>
#include "utils/logger.hpp"
#include "utils/config.hpp"

int main(int /* argc */, char* argv[]) {
    try {
        btd::Logger::info("Starting Brain Tumor Detection - Prediction Mode");
        btd::Logger::info("Project: " + std::string(btd::Config::PROJECT_NAME));
        btd::Logger::info("Version: " + std::string(btd::Config::VERSION));
        
        if (argv[1] == nullptr) {
            btd::Logger::error("Usage: predict <image_path>");
            return 1;
        }
        
        // TODO: Implement prediction logic
        btd::Logger::info("Prediction initialization completed");
        
        return 0;
    } catch (const std::exception& e) {
        btd::Logger::error(std::string("Prediction failed: ") + e.what());
        return 1;
    }
}
