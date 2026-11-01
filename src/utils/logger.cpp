#include "utils/logger.hpp"
#include <chrono>
#include <iomanip>

namespace btd {

Logger::Level Logger::currentLevel = Logger::Level::INFO;

void Logger::setLevel(Level level) {
    currentLevel = level;
}

void Logger::debug(const std::string& message) {
    log(Level::DEBUG, message);
}

void Logger::info(const std::string& message) {
    log(Level::INFO, message);
}

void Logger::warning(const std::string& message) {
    log(Level::WARNING, message);
}

void Logger::error(const std::string& message) {
    log(Level::ERROR, message);
}

void Logger::critical(const std::string& message) {
    log(Level::CRITICAL, message);
}

void Logger::log(Level level, const std::string& message) {
    if (level < currentLevel) {
        return;
    }
    
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    
    const char* levelStr = "";
    switch (level) {
        case Level::DEBUG:    levelStr = "DEBUG"; break;
        case Level::INFO:     levelStr = "INFO"; break;
        case Level::WARNING:  levelStr = "WARNING"; break;
        case Level::ERROR:    levelStr = "ERROR"; break;
        case Level::CRITICAL: levelStr = "CRITICAL"; break;
    }
    
    std::cerr << "[" << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S") 
              << "] [" << levelStr << "] " << message << std::endl;
}

} // namespace btd
