#include <iostream>
#include "utils/logger.hpp"
#include "utils/config.hpp"

int main(int /* argc */, char* /* argv */[]) {
    try {
        btd::Logger::info("Starting Brain Tumor Detection - Training Mode");
        btd::Logger::info("Project: " + std::string(btd::Config::PROJECT_NAME));
        btd::Logger::info("Version: " + std::string(btd::Config::VERSION));
        
        // TODO: Implement training logic
        btd::Logger::info("Training initialization completed");
        
        return 0;
    } catch (const std::exception& e) {
        btd::Logger::error(std::string("Training failed: ") + e.what());
        return 1;
    }
}
