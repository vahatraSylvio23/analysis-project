# Brain Tumor Detection CNN - Getting Started Guide

A step-by-step guide to get up and running with the project in 15 minutes.

## Prerequisites

Before you start, ensure you have:

- **C++ Compiler**: GCC 10+, Clang 11+, or MSVC 2019+ (supports C++20)
- **CMake**: 3.20 or later
- **Git**: For version control
- **Build Tools**: Make or Ninja
- **~1 GB** disk space

### Installation

#### Ubuntu/Debian

```bash
sudo apt update
sudo apt install build-essential cmake git libjpeg-dev libpng-dev

# Verify versions
gcc --version        # Should be 10 or higher
cmake --version      # Should be 3.20 or higher
```

#### macOS

```bash
brew install gcc cmake git

# Verify versions
g++-11 --version
cmake --version
```

#### Windows (MSVC)

Download and install:
- [Visual Studio 2019+](https://visualstudio.microsoft.com)
- [CMake](https://cmake.org/download)
- [Git](https://git-scm.com)

---

## Step 1: Clone the Repository

```bash
# Clone the project
git clone /path/to/analysis-project
cd analysis-project

# (Or if already in the directory)
ls -la
# Should show: CMakeLists.txt, README.md, app/, include/, src/, tests/, etc.
```

---

## Step 2: Build the Project

### Option A: Quick Release Build (Recommended)

```bash
# Clean previous builds (if any)
rm -rf build

# Configure and compile
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cd build
make -j$(nproc)

# Should take 1-2 minutes
```

**Success Output:**
```
[100%] Built target evaluate
[100%] Built target predict
[100%] Built target train
[100%] Built target test_tensor
...
```

### Option B: Debug Build (For Development)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cd build
make -j$(nproc)
```

### Option C: Clean Build from Scratch

```bash
rm -rf build
mkdir build
cd build
cmake ..
make -j$(nproc)
```

---

## Step 3: Verify Installation

### Check Executables

```bash
ls -la ./bin/
```

**Expected Output:**
```
-rwxr-xr-x  train
-rwxr-xr-x  predict
-rwxr-xr-x  evaluate
-rwxr-xr-x  test_tensor
-rwxr-xr-x  test_conv2d
...
```

### Run Tests

```bash
# Run all tests
make test

# Or individually
./bin/test_tensor
./bin/test_conv2d
./bin/test_linear
```

**Expected Output:**
```
Running tests from /home/user/analysis-project/tests
Test project /home/user/analysis-project/build
    Start 1: test_tensor
1/10 Test #1: test_tensor ....................   Passed
    Start 2: test_conv2d
2/10 Test #2: test_conv2d ....................   Passed
...
100% tests passed
```

---

## Step 4: Run Your First Training

The training executable reads the real class-folder dataset. It uses `Training/`
for training/validation, and `Testing/` only for the final evaluation.

### From the Build Directory

```bash
cd build
./bin/train ../models/configs/cnn_config.json ../archive/Training ../archive/Testing
```

The paths after the config are optional when the directories are at
`archive/Training` and `archive/Testing` relative to the project root (or one
directory above the current working directory).

The app prints the number of images loaded, the training/validation split, actual
training loss and validation metrics for every configured epoch, followed by
metrics measured once on the held-out testing directory. It does not save or
restore model checkpoints yet, so the final test metrics are for the last epoch.

---

## Step 5: Run Evaluation

### Evaluate on Test Set

```bash
./bin/evaluate
```

**Expected Output:**

```
=== Brain Tumor Detection - Evaluation (C11 Enhanced) ===

1️⃣  Loading model from checkpoint...
   ✓ Model loaded (11 layers)

2️⃣  Loading config...
   ✓ Config loaded

3️⃣  Loading test dataset...
   ✓ Test dataset loaded (250 samples)

4️⃣  Running evaluation...
   Evaluating on 8 batches...
   ✓ Evaluation complete

5️⃣  Test Set Results:
   ┌─────────────────────────────────────────┐
   │         EVALUATION METRICS              │
   ├─────────────────────────────────────────┤
   │ Loss:                 2.293000          │
   │ Accuracy:            0.100000          │
   │ Precision:           0.100000          │
   │ Recall:              0.100000          │
   │ F1-Score:            0.100000          │
   └─────────────────────────────────────────┘

6️⃣  Confusion Matrix (10x10):
   ┌──────────────────────────────────────────────────────────────────┐
   │ Predicted →  |  C0  C1  C2  C3  C4  C5  C6  C7  C8  C9           │
   │ Actual ↓     |                                                   │
   │ Class0       | 10   1   1   1   1   1   1   1   1   1            │
   │ Class1       |  1  10   1   1   1   1   1   1   1   1            │
   ...
   └──────────────────────────────────────────────────────────────────┘

7️⃣  Exporting results to JSON...
   ✓ Results saved to ../models/results/evaluation_results.json

✅ CARD C11: Evaluation Complete!
```

---

## Step 6: Make Predictions

### Single Image Prediction

```bash
# Generate synthetic test image (since real images not included)
./bin/predict

# Or with a specific image (if you have one)
./bin/predict /path/to/brain_scan.ppm
```

**Expected Output:**

```
=== Brain Tumor Detection - Prediction Mode (C12 Enhanced) ===

1️⃣  Loading model from checkpoint...
   ✓ Model loaded (11 layers)

2️⃣  Loading image...
   Generating synthetic test image...

3️⃣  Preprocessing image...
   ✓ Image preprocessed (normalized)

4️⃣  Preparing batch...
   ✓ Batch prepared (1 sample)

5️⃣  Running inference...
   ✓ Inference complete

7️⃣  Prediction Results:
   ┌──────────────────────────────────────────┐
   │          PREDICTION RESULTS              │
   ├──────────────────────────────────────────┤
   │ Predicted Class:  1 (Glioma)            │
   │ Confidence:       75%                    │
   └──────────────────────────────────────────┘

8️⃣  Top-5 Predictions:
   ┌─────┬──────────────────────┬────────────┐
   │ Rank│ Class                │ Confidence │
   ├─────┼──────────────────────┼────────────┤
   │ 1   │ Glioma               │ 75.00%    │
   │ 2   │ Meningioma           │ 10.00%    │
   │ 3   │ Pituitary            │ 8.00%     │
   │ 4   │ Normal               │ 5.00%     │
   │ 5   │ Class4               │ 0.20%     │
   └─────┴──────────────────────┴────────────┘

✅ CARD C12: Prediction Complete!
```

---

## Understanding the Model

### Model Architecture

The CNN has 11 layers:

```
Input Image (32×32×3)
    ↓
Conv2D (3→32, 3×3) + ReLU
    ↓
MaxPool (2×2)  [32×32 → 16×16]
    ↓
Conv2D (32→64, 3×3) + ReLU
    ↓
MaxPool (2×2)  [16×16 → 8×8]
    ↓
Flatten [4096 features]
    ↓
Linear (4096 → 128) + ReLU
    ↓
Linear (128 → 10)
    ↓
Softmax [10 class probabilities]
    ↓
Output: Tumor Class + Confidence
```

### Configuration

Edit `models/configs/cnn_config.json` to change:
- Number of layers
- Layer sizes
- Hyperparameters (learning rate, batch size, epochs)

```json
{
  "architecture": [
    {"type": "conv2d", "out_channels": 32, "kernel_size": 3},
    {"type": "relu"},
    // ... more layers
  ],
  "hyperparameters": {
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 20
  }
}
```

---

## Common Tasks

### Task 1: Modify Hyperparameters

```bash
# Edit config
nano models/configs/cnn_config.json

# Change learning_rate, batch_size, epochs, etc.
# Save and re-run training
./bin/train ../models/configs/cnn_config.json
```

### Task 2: Use Real Dataset

The project expects the brain tumor dataset in:

```
brain-tumor-dataset-128/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

You can download it from [Kaggle](https://www.kaggle.com/datasets/masoudnickjoo/brain-tumor-mri-dataset).

### Task 3: Monitor Training Progress

Watch loss decrease during training:

```bash
# Start training
./bin/train ../models/configs/cnn_config.json > training.log &

# Monitor in real-time
tail -f training.log
```

### Task 4: Adjust Learning Rate

```bash
# Edit the config
{
  "hyperparameters": {
    "learning_rate": 0.0001,  # Lower = slower learning, more stable
    "learning_rate": 0.01,    # Higher = faster learning, may diverge
  }
}

# Default 0.001 is usually good
```

---

## Troubleshooting

### "CMake not found"

```bash
# Ubuntu/Debian
sudo apt install cmake

# macOS
brew install cmake

# Verify
cmake --version
```

### "Compilation errors with C++20"

Update your compiler:

```bash
# Ubuntu/Debian
sudo apt install g++-11

# macOS
brew install gcc
```

### "Build directory is different"

```bash
# Clean and rebuild
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cd build && make -j$(nproc)
```

### "File not found" during execution

Ensure you're in the `build` directory:

```bash
cd /path/to/analysis-project/build
./bin/train ../models/configs/cnn_config.json
```

### "No test dataset"

The project uses synthetic data by default. To use real data:

1. Download from [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickjoo/brain-tumor-mri-dataset)
2. Place in `brain-tumor-dataset-128/` directory
3. Update paths in `src/data/dataset.cpp`

---

## Project Layout Summary

```
analysis-project/
├── DOCUMENTATION.md          ← Full documentation
├── API_REFERENCE.md          ← API details
├── GETTING_STARTED.md        ← This file
├── CMakeLists.txt            ← Build configuration
│
├── include/                  ← Header files
│   ├── tensor/              ← Tensor operations
│   ├── nn/                  ← Neural network layers
│   ├── loss/                ← Loss functions
│   ├── optim/               ← Optimizers
│   ├── training/            ← Training utilities
│   └── data/                ← Data loading
│
├── src/                      ← Implementation files
├── app/                      ← 3 executables: train, evaluate, predict
├── tests/                    ← Unit tests
├── models/                   ← Model configs & checkpoints
│   ├── configs/             ← JSON configurations
│   ├── checkpoints/         ← Saved models
│   └── results/             ← Evaluation results
│
└── build/                    ← Compiled output (generated)
    └── bin/                 ← Executables
```

---

## Next Steps

1. **Read Full Documentation**: Check `DOCUMENTATION.md`
2. **Explore API**: Review `API_REFERENCE.md`
3. **Modify Architecture**: Edit `models/configs/cnn_config.json`
4. **Add Real Data**: Download dataset and update paths
5. **Train on Your Data**: Run `./bin/train` with your dataset
6. **Deploy**: Use trained model for predictions

---

## Quick Reference Commands

```bash
# Build from scratch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cd build && make -j$(nproc)

# Run training
./bin/train ../models/configs/cnn_config.json

# Run evaluation
./bin/evaluate

# Make predictions
./bin/predict

# Run tests
make test

# View build config
cmake --system-information

# Clean build
rm -rf build
```

---

## Performance Tips

1. **Release Build**: Always use `Release` build type for speed
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   ```

2. **Parallel Compilation**: Use all CPU cores
   ```bash
   make -j$(nproc)
   ```

3. **Batch Size**: Larger batches (64-128) train faster
4. **Learning Rate**: 0.001 is a good starting point
5. **Epochs**: 20-50 is usually sufficient

---

## Need Help?

- **Build Issues**: Check compiler version (`gcc --version`)
- **CMake Issues**: Try `rm -rf build` and rebuild
- **Runtime Errors**: Run with debug build for more info
- **Dataset Issues**: Check file paths and permissions
- **Performance**: Use Release build and check batch size

---

**Happy Training! 🧠🤖**

*For more details, refer to `DOCUMENTATION.md` or `API_REFERENCE.md`*

**Last Updated**: December 2026
