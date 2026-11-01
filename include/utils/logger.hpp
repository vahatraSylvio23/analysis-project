#ifndef BTD_LOGGER_HPP
#define BTD_LOGGER_HPP

#include <string>
#include <iostream>

namespace btd {

/**
 * @brief Logging utility for the Brain Tumor Detection project
 */
class Logger {
public:
    enum class Level {
        DEBUG,
        INFO,
        WARNING,
        ERROR,
        CRITICAL
    };
    
    /**
     * @brief Set the logging level
     * @param level The logging level to set
     */
    static void setLevel(Level level);
    
    /**
     * @brief Log a debug message
     * @param message The message to log
     */
    static void debug(const std::string& message);
    
    /**
     * @brief Log an info message
     * @param message The message to log
     */
    static void info(const std::string& message);
    
    /**
     * @brief Log a warning message
     * @param message The message to log
     */
    static void warning(const std::string& message);
    
    /**
     * @brief Log an error message
     * @param message The message to log
     */
    static void error(const std::string& message);
    
    /**
     * @brief Log a critical message
     * @param message The message to log
     */
    static void critical(const std::string& message);
    
private:
    static Level currentLevel;
    
    /**
     * @brief Format and print a log message
     * @param level The log level
     * @param message The message to log
     */
    static void log(Level level, const std::string& message);
};

} // namespace btd

#endif // BTD_LOGGER_HPP
