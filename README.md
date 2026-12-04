# Brain Tumor Detection - CNN Implementation in C++

A Convolutional Neural Network (CNN) implementation from scratch in C++20 for classifying brain MRI images.

## Project Overview

This project implements a deep learning framework entirely in C++, designed to classify brain tumor types from MRI images. The architecture includes:

- Custom tensor implementation
- Neural network layers (Conv2D, ReLU, MaxPool2D, Linear, Softmax)
- Training loop with SGD optimizer
- Loss functions (Cross-Entropy)
- Evaluation metrics (Accuracy, Precision, Recall, F1-Score)

## Requirements

- **C++20** or later
- **CMake** 3.20 or later
- A modern C++ compiler (GCC, Clang, or MSVC)
- **libjpeg** and **libpng** development libraries for image decoding

## Building the Project

### 1. Configure from the project root

```bash
cd <project-root>
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

`build/` is generated locally and is **not** committed: `CMakeCache.txt` contains absolute paths from the machine that created it. If you get a "current CMakeCache.txt directory is different" error, regenerate it:

```bash
cmake -S . -B build --fresh   # CMake >= 3.24
# or: rm -rf build && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

### 2. Compile the project

```bash
make -j$(nproc)
```

### 3. Run tests

```bash
make test
```

## Project Structure

```
brain-tumor-detection/
├── include/          # Header files
│   ├── data/        # Data loading and preprocessing
│   ├── tensor/      # Tensor implementation
│   ├── nn/          # Neural network layers
│   ├── loss/        # Loss functions
│   ├── optim/       # Optimizers
│   ├── training/    # Training utilities
│   └── utils/       # Utilities (logger, config)
├── src/             # Implementation files
├── app/             # Application entry points
│   ├── train.cpp    # Training script
│   ├── predict.cpp  # Prediction script
│   └── evaluate.cpp # Evaluation script
├── tests/           # Unit tests
├── datasets/        # Data directories
├── models/          # Model checkpoints and configs
├── logs/            # Training logs
├── CMakeLists.txt   # Build configuration
└── README.md        # This file
```

## Usage

### Training

```bash
./build/bin/train
```

Training saves the model with the lowest validation loss to
`models/checkpoints/best_model.bin` and restores that checkpoint before the
final held-out test evaluation.

### Prediction

```bash
./build/bin/predict <image_path>
```

An optional second argument selects a checkpoint:
`./build/bin/predict <image_path> [checkpoint_path]`.

### Evaluation

```bash
./build/bin/evaluate
```

Optional arguments are
`./build/bin/evaluate [checkpoint_path] [test_directory] [results_json]`.
Evaluation validates the dataset class order against checkpoint metadata and
writes measured metrics and a confusion matrix to `models/results/evaluation_results.json`.

### Running Tests

```bash
cd build
make test
```

Or run individual tests:

```bash
./build/bin/test_tensor
./build/bin/test_conv2d
./build/bin/test_relu
./build/bin/test_maxpool2d
./build/bin/test_training
./build/bin/test_loss
./build/bin/test_optim
./build/bin/test_integration
```

## Compiler Configuration

The project is configured with:

- **C++ Standard**: C++20
- **Warning Flags**: `-Wall -Wextra -Wpedantic`
- **Optimization**: `-O3` for Release builds

## Architecture

### Core Components

1. **Tensor**: Multi-dimensional array for storing numerical data
2. **Layers**: Base layer class with Conv2D, ReLU, MaxPool2D, Flatten, Linear, Softmax implementations
3. **Sequential Model**: Container for stacking layers
4. **Loss Functions**: Cross-Entropy loss
5. **Optimizers**: SGD with momentum support
6. **Metrics**: Accuracy, Precision, Recall, F1-Score
7. **Data Handling**: Image loading, preprocessing, and dataset management

### Dependencies

The core implementation uses the standard C++ library. Image loading requires
libjpeg and libpng.

## Building Options

### With different build types:

```bash
# Debug build
cmake .. -DCMAKE_BUILD_TYPE=Debug

# Release build (optimized)
cmake .. -DCMAKE_BUILD_TYPE=Release
```

### Clean build:

```bash
rm -rf build
mkdir build
cd build
cmake ..
make
```

## File Compilation Summary

- **Library**: 1 static library (btd_core)
- **Executables**: 3 (train, predict, evaluate)
- **Tests**: 5 unit tests
- **Total Source Files**: 37 files (20 headers + 17 implementations)

## Notes

- All source files follow C++20 standards
- Strict compilation warnings are enabled
- The project is modular and extensible
- All placeholder implementations are ready for feature development

## Future Enhancements

- Implement batch processing
- Add multi-threaded training
- GPU acceleration support

---

**Version**: 1.0.0  
**Language**: C++20  
**Build System**: CMake 3.20+
