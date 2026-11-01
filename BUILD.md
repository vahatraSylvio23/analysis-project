# Build Instructions

## Prerequisites

- C++20 compatible compiler (GCC 11+, Clang 13+, MSVC 2019+)
- CMake 3.20 or later
- Make or Ninja

## Quick Start

### 1. Configure the project

```bash
cd brain-tumor-detection
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
```

### 2. Build

```bash
make -j$(nproc)
```

### 3. Run tests

```bash
make test
```

### 4. Run applications

```bash
# Training
./bin/train

# Prediction
./bin/predict image.png

# Evaluation
./bin/evaluate
```

## Detailed Build Options

### Debug build with symbols

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
```

### Release build (optimized)

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### With verbose output

```bash
make VERBOSE=1
```

## Testing

### Run all tests

```bash
make test
```

### Run individual tests

```bash
./bin/test_tensor
./bin/test_conv2d
./bin/test_relu
./bin/test_maxpool2d
./bin/test_training
```

### Run tests with verbose output

```bash
ctest --verbose
```

## Installation

```bash
make install
```

This installs binaries and headers to the system directories.

## Cleaning

### Clean build artifacts

```bash
make clean
```

### Remove entire build directory

```bash
rm -rf build
```

## Troubleshooting

### CMake not found

```bash
# Install CMake
# Ubuntu/Debian:
sudo apt-get install cmake

# macOS:
brew install cmake

# Windows: Download from cmake.org
```

### C++ compiler not found

```bash
# Install GCC (Ubuntu/Debian)
sudo apt-get install g++ build-essential

# Install Clang (Ubuntu/Debian)
sudo apt-get install clang

# macOS (XCode tools)
xcode-select --install
```

### Build fails with compiler errors

Make sure you have C++20 support:

```bash
g++ --version  # Should be 11 or later
clang++ --version  # Should be 13 or later
```

## Build Output

After successful build:

- `lib/libbtd_core.a` - Static library
- `bin/train` - Training executable
- `bin/predict` - Prediction executable
- `bin/evaluate` - Evaluation executable
- `bin/test_*` - Test executables

## Compiler Flags

The project is configured with strict compilation flags:

```
-Wall -Wextra -Wpedantic -Werror -std=c++20 -O3 (Release)
```

These ensure:
- All warnings are treated as errors
- Maximum warning levels
- C++20 standard compliance
- Full optimization in Release builds

## Performance

For maximum performance:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native"
make -j$(nproc)
```

The `-march=native` flag enables optimizations specific to your CPU.
