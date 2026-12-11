cmake_minimum_required(VERSION 3.20)
project(BrainTumorDetection VERSION 1.0.0 LANGUAGES CXX)

find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable compiler warnings
if(MSVC)
    add_compile_options(/W4 /WX)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

# Set output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Main project include directory
include_directories(${PROJECT_SOURCE_DIR}/include)

# ========================
# Source Files
# ========================

# Data handling sources
set(DATA_SOURCES
    src/data/image_loader.cpp
    src/data/image_preprocessor.cpp
    src/data/dataset.cpp
)

# Tensor sources
set(TENSOR_SOURCES
    src/tensor/tensor.cpp
)

# Neural network layer sources
set(NN_SOURCES
    src/nn/conv2d.cpp
    src/nn/relu.cpp
    src/nn/maxpool2d.cpp
    src/nn/flatten.cpp
    src/nn/linear.cpp
    src/nn/softmax.cpp
    src/nn/sequential.cpp
    src/nn/brain_tumor_model.cpp
    src/nn/model_checkpoint.cpp
)

# Loss function sources
set(LOSS_SOURCES
    src/loss/cross_entropy.cpp
)

# Optimizer sources
set(OPTIM_SOURCES
    src/optim/sgd.cpp
)

# Training sources
set(TRAINING_SOURCES
    src/training/trainer.cpp
    src/training/metrics.cpp
)

# Utility sources
set(UTILS_SOURCES
    src/utils/logger.cpp
)

# Combine all library sources
set(LIBRARY_SOURCES
    ${DATA_SOURCES}
    ${TENSOR_SOURCES}
    ${NN_SOURCES}
    ${LOSS_SOURCES}
    ${OPTIM_SOURCES}
    ${TRAINING_SOURCES}
    ${UTILS_SOURCES}
)

# ========================
# Library Target
# ========================

add_library(btd_core STATIC ${LIBRARY_SOURCES})
target_include_directories(btd_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(btd_core PUBLIC JPEG::JPEG PNG::PNG)

# ========================
# Executable Targets
# ========================

# Train executable
add_executable(train app/train.cpp)
target_link_libraries(train PRIVATE btd_core)

# Predict executable
add_executable(predict app/predict.cpp)
target_link_libraries(predict PRIVATE btd_core)

# Evaluate executable
add_executable(evaluate app/evaluate.cpp)
target_link_libraries(evaluate PRIVATE btd_core)

# ========================
# Testing
# ========================

enable_testing()

# Test files
set(TEST_SOURCES
    tests/test_tensor.cpp
    tests/test_conv2d.cpp
    tests/test_relu.cpp
    tests/test_maxpool2d.cpp
    tests/test_flatten.cpp
    tests/test_training.cpp
    tests/test_model_checkpoint.cpp
    tests/test_trainer.cpp    
    tests/test_metrics.cpp
    tests/test_loss.cpp
    tests/test_optim.cpp
    tests/test_integration.cpp
)

# Create test executables
foreach(test_src ${TEST_SOURCES})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE btd_core)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# ========================
# Compiler Flags
# ========================

if(MSVC)
    # MSVC specific flags
    target_compile_options(btd_core PRIVATE /std:c++latest)
else()
    # GCC/Clang specific flags
    target_compile_options(btd_core PRIVATE -std=c++20 -Wall -Wextra -Wpedantic)
    
    # Add optimization flags for Release builds
    if(CMAKE_BUILD_TYPE MATCHES Release)
        target_compile_options(btd_core PRIVATE -O3)
    endif()
endif()

# ========================
# Installation
# ========================

install(TARGETS train predict evaluate
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/
    DESTINATION include
)
