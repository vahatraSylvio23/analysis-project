# Brain Tumor Detection CNN - Complete Documentation

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Getting Started](#getting-started)
4. [Project Structure](#project-structure)
5. [Core Components](#core-components)
6. [Usage Guide](#usage-guide)
7. [Development Guide](#development-guide)
8. [API Reference](#api-reference)
9. [Build & Testing](#build--testing)
10. [Troubleshooting](#troubleshooting)

---

## Project Overview

**Brain Tumor Detection CNN** is a Convolutional Neural Network implementation built entirely in modern C++20, designed to classify brain MRI images into four tumor types:
- **Normal**: No tumor detected
- **Glioma**: Brain tumor originating from glial cells
- **Meningioma**: Tumor originating from meninges (brain membranes)
- **Pituitary**: Tumor affecting the pituitary gland

### Key Features

- **100% C++20 Implementation**: No external deep learning libraries required (only stdlib)
- **Custom Neural Network Framework**: Complete implementation of tensor operations, layers, and training pipeline
- **Multiple Application Modes**: Training, evaluation, and single-image inference
- **Configuration-Driven Architecture**: JSON-based model configuration for flexibility
- **Comprehensive Testing**: Unit tests for all major components
- **Production-Ready Pipeline**: Checkpoint saving, metrics tracking, and result export

### Technology Stack

- **Language**: C++20
- **Build System**: CMake 3.20+
- **Compiler**: GCC, Clang, or MSVC
- **Dependencies**: Standard C++ Library, libjpeg, and libpng

---

## Architecture

### High-Level System Design

```
┌─────────────────────────────────────────────────────────────┐
│                    Brain Tumor Detection CNN                │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                 │
│  │  Train   │  │ Evaluate │  │ Predict  │                 │
│  │  Pipeline│  │ Pipeline │  │ Pipeline │                 │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘                 │
│       │             │             │                        │
│       └─────────────┼─────────────┘                        │
│                     │                                      │
│            ┌────────▼────────┐                            │
│            │   Sequential    │                            │
│            │   Model (11     │                            │
│            │   Layers)       │                            │
│            └────────┬────────┘                            │
│                     │                                      │
│    ┌────────────────┼────────────────┐                    │
│    │                │                │                    │
│    ▼                ▼                ▼                    │
│ ┌───────────┐  ┌──────────┐  ┌──────────┐               │
│ │  Loss Fn  │  │ Optimizer│  │ Trainer  │               │
│ │(CrossEntr)│  │ (SGD)    │  │          │               │
│ └───────────┘  └──────────┘  └──────────┘               │
│                                                              │
│            ┌───────────────────────────┐                   │
│            │ Core Components           │                   │
│            ├───────────────────────────┤                   │
│            │ • Tensor (Multi-dim)      │                   │
│            │ • Conv2D Layer            │                   │
│            │ • ReLU Activation         │                   │
│            │ • MaxPool2D Layer         │                   │
│            │ • Flatten Layer           │                   │
│            │ • Linear Layer            │                   │
│            │ • Softmax Activation      │                   │
│            │ • Metrics (Accuracy, etc.)│                   │
│            │ • Dataset Management      │                   │
│            └───────────────────────────┘                   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### CNN Model Architecture

The model is a 11-layer Convolutional Neural Network:

```
Input (32x32x3 RGB Image)
    ↓
Conv2D (3→32, 3x3 kernel, padding=1) + ReLU
    ↓
MaxPool2D (2x2 stride=2)  [downsamples to 16x16]
    ↓
Conv2D (32→64, 3x3 kernel, padding=1) + ReLU
    ↓
MaxPool2D (2x2 stride=2)  [downsamples to 8x8]
    ↓
Flatten  [8x8x64 → 4096]
    ↓
Linear (4096 → 128) + ReLU
    ↓
Linear (128 → 10) + Softmax
    ↓
Output: 10 class probabilities
```

### Component Interaction Flow

```
1. Data Loading
   └─ ImageLoader → ImagePreprocessor → Dataset

2. Model Building
   └─ Sequential Model ← Layer Stack (defined in cnn_config.json)

3. Training
   └─ Trainer ← [Model, Loss Function, Optimizer, Dataset]
      └─ Forward Pass → Compute Loss → Backward Pass → Update Weights

4. Evaluation
   └─ Trainer.evaluate() → Metrics (Accuracy, Precision, Recall, F1)

5. Prediction
   └─ Model.forward() → ArgMax → Class + Confidence
```

---

## Getting Started

### Prerequisites

- **C++20 Compiler**: GCC 10+, Clang 11+, or MSVC 2019+
- **CMake**: 3.20 or later
- **Build Tools**: Make or Ninja

### Quick Start (5 minutes)

1. **Clone and Navigate**
   ```bash
   cd /path/to/analysis-project
   ```

2. **Build the Project**
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cd build
   make -j$(nproc)
   ```

3. **Run Training**
   ```bash
   ./bin/train models/configs/cnn_config.json
   ```

4. **Run Evaluation**
   ```bash
   ./bin/evaluate
   ```

5. **Make a Prediction**
   ```bash
   ./bin/predict path/to/image.ppm
   ```

### Expected Output

The executable loads the configured class-folder dataset, reports actual
training loss and validation metrics for each configured epoch, and evaluates
the separate testing directory once at the end. Exact counts and metric values
depend on the dataset and training run. The lowest-validation-loss weights are
saved to `models/checkpoints/best_model.bin` and restored before final testing.
Checkpoints include the architecture identifier, input shape, ordered class
names, parameter shapes, and parameter values.

---

## Project Structure

```
analysis-project/
├── CMakeLists.txt              # Build configuration
├── README.md                   # Project readme
├── DOCUMENTATION.md            # This file
│
├── include/                    # Header files
│   ├── tensor/
│   │   └── tensor.hpp         # Multi-dimensional tensor class
│   ├── nn/
│   │   ├── layer.hpp          # Base layer class
│   │   ├── sequential.hpp     # Sequential model container
│   │   ├── conv2d.hpp         # Convolution 2D layer
│   │   ├── relu.hpp           # ReLU activation
│   │   ├── maxpool2d.hpp      # Max pooling layer
│   │   ├── flatten.hpp        # Flatten layer
│   │   ├── linear.hpp         # Fully connected layer
│   │   └── softmax.hpp        # Softmax activation
│   ├── loss/
│   │   └── cross_entropy.hpp  # Cross-entropy loss function
│   ├── optim/
│   │   └── sgd.hpp            # SGD optimizer
│   ├── training/
│   │   ├── trainer.hpp        # Training orchestrator
│   │   └── metrics.hpp        # Evaluation metrics
│   ├── data/
│   │   ├── dataset.hpp        # Dataset management
│   │   ├── image_loader.hpp   # Image loading utilities
│   │   └── image_preprocessor.hpp  # Image preprocessing
│   └── utils/
│       ├── logger.hpp         # Logging utilities
│       └── config.hpp         # Project configuration
│
├── src/                        # Implementation files
│   ├── tensor/
│   │   └── tensor.cpp
│   ├── nn/
│   │   ├── conv2d.cpp
│   │   ├── relu.cpp
│   │   ├── maxpool2d.cpp
│   │   ├── flatten.cpp
│   │   ├── linear.cpp
│   │   ├── softmax.cpp
│   │   └── sequential.cpp
│   ├── loss/
│   │   └── cross_entropy.cpp
│   ├── optim/
│   │   └── sgd.cpp
│   ├── training/
│   │   ├── trainer.cpp
│   │   └── metrics.cpp
│   ├── data/
│   │   ├── image_loader.cpp
│   │   ├── image_preprocessor.cpp
│   │   └── dataset.cpp
│   └── utils/
│       └── logger.cpp
│
├── app/                        # Application entry points
│   ├── train.cpp              # Training executable
│   ├── predict.cpp            # Prediction executable
│   └── evaluate.cpp           # Evaluation executable
│
├── tests/                      # Unit tests
│   ├── test_tensor.cpp
│   ├── test_conv2d.cpp
│   ├── test_relu.cpp
│   ├── test_maxpool2d.cpp
│   ├── test_training.cpp
│   ├── test_trainer.cpp
│   ├── test_metrics.cpp
│   ├── test_loss.cpp
│   ├── test_optim.cpp
│   └── test_integration.cpp
│
├── models/                     # Model artifacts
│   ├── configs/
│   │   └── cnn_config.json    # Model architecture config
│   ├── checkpoints/            # Saved model weights
│   └── results/                # Evaluation results (JSON)
│
├── brain-tumor-dataset-128/   # Dataset directory
│   ├── Training/
│   │   ├── glioma/            # Glioma training images
│   │   ├── meningioma/        # Meningioma training images
│   │   ├── pituitary/         # Pituitary training images
│   │   └── notumor/           # Normal brain scans
│   └── Testing/
│       ├── glioma/            # Glioma test images
│       ├── meningioma/        # Meningioma test images
│       ├── pituitary/         # Pituitary test images
│       └── notumor/           # Normal test images
│
├── build/                      # Build output directory (generated)
│   ├── bin/                    # Compiled executables
│   ├── lib/                    # Static libraries
│   └── CMakeFiles/             # CMake build files
│
└── logs/                       # Training logs (generated)
    └── training_*.log
```

### Directory Descriptions

| Directory | Purpose |
|-----------|---------|
| `include/` | Public API headers for all components |
| `src/` | Implementation files for headers |
| `app/` | Three standalone executables |
| `tests/` | Unit and integration tests |
| `models/configs/` | JSON configuration for model architecture |
| `models/checkpoints/` | Saved model weights and training checkpoints |
| `models/results/` | Exported evaluation metrics in JSON format |
| `brain-tumor-dataset-128/` | 128x128 brain MRI image dataset |
| `build/` | Compilation output (not committed) |

---

## Core Components

### 1. Tensor Class (`include/tensor/tensor.hpp`)

The fundamental data structure for all numerical operations.

**Key Features:**
- Multi-dimensional array support
- Element-wise operations (add, subtract, multiply)
- Matrix multiplication for 2D tensors
- Reduction operations (sum, mean, max, min)
- Reshape and transpose operations
- Automatic memory management with std::vector

**Usage:**
```cpp
// Create a 3D tensor (batch_size, height, width, channels)
Tensor input({32, 32, 32, 3});

// Fill with random values
input.fillRandom();

// Element-wise operations
Tensor output = input.add(other);

// Reshape
Tensor reshaped = input.reshape({32, 3072});

// Get statistics
float max_val = input.max();
float min_val = input.min();
Tensor means = input.mean(0);  // Mean along dimension 0
```

**Method Categories:**
- **Construction**: `Tensor(shape)`
- **Data Access**: `data()`, `shape()`, `size()`, `ndim()`
- **Element-wise**: `add()`, `subtract()`, `multiply()`, `scalarMultiply()`
- **Matrix Operations**: `matmul()` (for 2D)
- **Reductions**: `sum()`, `mean()`, `max()`, `min()`
- **Utilities**: `reshape()`, `transpose()`, `clone()`, `fill()`, `fillRandom()`

---

### 2. Layer System (`include/nn/layer.hpp`)

Base class for all neural network layers with forward/backward propagation.

**Available Layers:**

#### Conv2D (Convolution 2D)
```cpp
// Constructor: Conv2D(in_channels, out_channels, kernel_size, stride, padding)
auto conv = std::make_shared<Conv2D>(3, 32, 3, 1, 1);

// Forward pass: applies convolution operation
Tensor output = conv->forward(input);  // Shape: (batch, 32, H, W)

// Backward pass: computes gradients
Tensor grad_input = conv->backward(grad_output);
```

#### ReLU (Rectified Linear Unit)
```cpp
auto relu = std::make_shared<ReLU>();

// Forward: max(0, x)
Tensor output = relu->forward(input);

// Backward: computes gradient
Tensor grad_input = relu->backward(grad_output);
```

#### MaxPool2D (Max Pooling)
```cpp
// Constructor: MaxPool2D(kernel_size, stride)
auto pool = std::make_shared<MaxPool2D>(2, 2);

// Forward: downsamples by taking max over windows
Tensor output = pool->forward(input);  // Reduces spatial dimensions by stride

// Backward: routes gradients back to max positions
Tensor grad_input = pool->backward(grad_output);
```

#### Flatten
```cpp
auto flatten = std::make_shared<Flatten>();

// Forward: reshapes (batch, C, H, W) → (batch, C*H*W)
Tensor output = flatten->forward(input);

// Backward: reshapes gradients back
Tensor grad_input = flatten->backward(grad_output);
```

#### Linear (Fully Connected)
```cpp
// Constructor: Linear(in_features, out_features)
auto linear = std::make_shared<Linear>(4096, 128);

// Forward: applies matrix multiplication + bias
Tensor output = linear->forward(input);

// Backward: computes gradients for weights, biases, and input
Tensor grad_input = linear->backward(grad_output);
```

#### Softmax
```cpp
auto softmax = std::make_shared<Softmax>();

// Forward: converts logits to probabilities
Tensor output = softmax->forward(input);  // Values sum to 1

// Backward: computes gradient
Tensor grad_input = softmax->backward(grad_output);
```

---

### 3. Sequential Model (`include/nn/sequential.hpp`)

Container that chains layers together sequentially.

**Usage:**
```cpp
Sequential model;

// Add layers in order
model.addLayer(std::make_shared<Conv2D>(3, 32, 3, 1, 1));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<MaxPool2D>(2, 2));
model.addLayer(std::make_shared<Conv2D>(32, 64, 3, 1, 1));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<Flatten>());
model.addLayer(std::make_shared<Linear>(4096, 128));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<Linear>(128, 10));
model.addLayer(std::make_shared<Softmax>());

// Forward pass
Tensor output = model.forward(input);

// Backward pass
Tensor grad_input = model.backward(grad_output);

// Get parameters and gradients for optimization
std::vector<Tensor*> params = model.getParameters();
std::vector<Tensor> grads = model.getGradients();
```

---

### 4. Loss Functions (`include/loss/cross_entropy.hpp`)

Computes loss and gradients for training.

**CrossEntropyLoss:**
```cpp
CrossEntropyLoss loss;

// Forward pass: computes cross-entropy between predictions and targets
float loss_value = loss.forward(predictions, targets);

// Backward pass: computes gradient w.r.t. predictions
Tensor grad = loss.backward();

// Mathematical formula:
// L = -Σ(y_i * log(p_i))
// where y_i is true label (one-hot) and p_i is predicted probability
```

---

### 5. Optimizers (`include/optim/sgd.hpp`)

Updates model parameters during training.

**SGD (Stochastic Gradient Descent):**
```cpp
// Constructor: SGD(learning_rate, momentum=0.0)
SGD optimizer(0.001f, 0.9f);  // With momentum

// Update step: applies gradient descent to parameters
optimizer.step(parameters, gradients);

// Update rule: param = param - lr * gradient
// With momentum: v = momentum * v - lr * gradient
//                param = param + v
```

---

### 6. Trainer (`include/training/trainer.hpp`)

Orchestrates the training loop.

**Usage:**
```cpp
// Create trainer
Trainer trainer(&model, &loss_fn, &optimizer);

// Train on batches
for (auto& batch : train_batches) {
    float loss = trainer.trainOnBatch(batch);
}

// Evaluate on test set
TrainingMetrics metrics = trainer.evaluate(test_batches);
```

**Responsibilities:**
- Manages forward/backward passes
- Tracks loss and metrics
- Handles checkpoint saving
- Coordinates optimizer updates

---

### 7. Metrics (`include/training/metrics.hpp`)

Computes evaluation metrics.

**Available Metrics:**
- **Accuracy**: Percentage of correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: 2 * (Precision * Recall) / (Precision + Recall)

```cpp
struct TrainingMetrics {
    float loss;        // Average loss
    float accuracy;    // Classification accuracy
    float precision;   // Positive prediction accuracy
    float recall;      // True positive detection rate
    float f1_score;    // Harmonic mean of precision and recall
};
```

---

### 8. Dataset Management (`include/data/dataset.hpp`)

Handles data loading and preprocessing.

**Features:**
- Loads images from directories
- Preprocesses (resizing, normalization)
- Creates batches
- Splits into train/val/test sets

**Usage:**
```cpp
// Load real dataset
Dataset dataset("path/to/dataset", 32);  // 32x32 images

// Or create synthetic dataset
Dataset synthetic_dataset(1000, 10);  // 1000 samples, 10 classes

// Split into train/val/test
auto [train_set, val_set, test_set] = dataset.splitInto(0.7f, 0.15f);

// Create batches
auto batches = train_set.getAllBatches(32);  // Batch size 32
```

---

### 9. Configuration System (`models/configs/cnn_config.json`)

JSON-based configuration for model architecture.

**Example Config:**
```json
{
  "architecture": [
    {"type": "conv2d", "out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1},
    {"type": "relu"},
    {"type": "maxpool2d", "kernel_size": 2, "stride": 2},
    {"type": "conv2d", "out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1},
    {"type": "relu"},
    {"type": "maxpool2d", "kernel_size": 2, "stride": 2},
    {"type": "flatten"},
    {"type": "linear", "out_features": 128},
    {"type": "relu"},
    {"type": "linear", "out_features": 10},
    {"type": "softmax"}
  ],
  "hyperparameters": {
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 20,
    "input_shape": [32, 32, 3],
    "num_classes": 10
  }
}
```

---

## Usage Guide

### Training Pipeline

**Command:**
```bash
./build/bin/train [config_path] [training_directory] [testing_directory]
```

**What it does:**
1. Loads JSON configuration
2. Builds model from architecture
3. Initializes loss function (CrossEntropyLoss)
4. Initializes optimizer (SGD)
5. Loads class-folder images from the training and testing directories
6. Splits only the training directory into training and validation subsets
7. Runs training and validation for the configured number of epochs
8. Evaluates once on the held-out testing directory
9. Logs measured metrics to console

The test directory is not used for training or validation. The best validation
checkpoint is saved and restored before the held-out test evaluation.

The output reports measured training loss and validation loss/accuracy/precision/
recall/F1 per epoch, followed by the same metrics on the held-out test data.

---

### Evaluation Pipeline

**Command:**
```bash
./build/bin/evaluate
```

**What it does:**
1. Loads trained model from checkpoint
2. Loads test dataset
3. Runs inference on all test samples
4. Computes metrics (accuracy, precision, recall, F1)
5. Displays confusion matrix
6. Exports results to JSON

**Example Output:**
```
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

7️⃣  Exporting results to JSON...
   ✓ Results saved to models/results/evaluation_results.json
```

---

### Prediction Pipeline

**Command:**
```bash
./build/bin/predict [image_path]
```

**What it does:**
1. Loads model from checkpoint
2. Loads and resizes the supplied image to the model input shape
3. Runs inference
4. Displays predicted class and confidence
5. Shows top-5 predictions

**Example Output:**
```
2️⃣  Loading image...
   Image path: test_image.ppm
   ✓ Image loaded successfully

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
   │ 3   │ Pituitary            │ 08.00%    │
   │ 4   │ Normal               │ 05.00%    │
   │ 5   │ Class4               │ 0.20%     │
   └─────┴──────────────────────┴────────────┘
```

---

## Development Guide

### Adding a New Layer Type

1. **Create Header** (`include/nn/my_layer.hpp`):
```cpp
#ifndef BTD_MY_LAYER_HPP
#define BTD_MY_LAYER_HPP

#include "layer.hpp"
#include "tensor/tensor.hpp"

namespace btd {

class MyLayer : public Layer {
public:
    MyLayer(/* parameters */);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    std::vector<Tensor*> getParameters() override;
    std::vector<Tensor> getGradients() const override;
    
private:
    // Layer state
};

} // namespace btd

#endif // BTD_MY_LAYER_HPP
```

2. **Create Implementation** (`src/nn/my_layer.cpp`):
```cpp
#include "nn/my_layer.hpp"

namespace btd {

MyLayer::MyLayer(/* parameters */) {
    // Initialize
}

Tensor MyLayer::forward(const Tensor& input) {
    // Implement forward logic
    return output;
}

Tensor MyLayer::backward(const Tensor& gradOutput) {
    // Implement backward logic
    return grad_input;
}

std::string MyLayer::getName() const {
    return "MyLayer";
}

} // namespace btd
```

3. **Update CMakeLists.txt**:
```cmake
set(NN_SOURCES
    # ... existing ...
    src/nn/my_layer.cpp
)
```

4. **Add Tests** (`tests/test_my_layer.cpp`):
```cpp
#include <gtest/gtest.h>
#include "nn/my_layer.hpp"

TEST(MyLayerTest, ForwardPass) {
    // Test implementation
}
```

---

### Modifying Model Architecture

1. Edit `models/configs/cnn_config.json`:
```json
{
  "architecture": [
    // Add or modify layers here
    {"type": "conv2d", "out_channels": 128, "kernel_size": 5, ...}
  ]
}
```

2. Update `app/train.cpp` if hardcoded model building needs changes

3. Rebuild:
```bash
cd build && make -j$(nproc)
```

---

### Adding Custom Hyperparameters

1. Add to `models/configs/cnn_config.json`:
```json
{
  "hyperparameters": {
    "learning_rate": 0.001,
    "momentum": 0.9,
    "weight_decay": 0.0001,
    "dropout_rate": 0.5
  }
}
```

2. Update `JsonConfig` struct in `app/train.cpp`:
```cpp
struct JsonConfig {
    float dropout_rate = 0.0;
    // Parse from JSON...
};
```

---

## API Reference

### Tensor API

```cpp
// Construction
Tensor(const std::vector<size_t>& shape);

// Properties
const std::vector<size_t>& shape() const;
size_t size() const;
size_t ndim() const;

// Data Access
float* data();
const float* data() const;

// Operations
Tensor add(const Tensor& other) const;
Tensor subtract(const Tensor& other) const;
Tensor multiply(const Tensor& other) const;
Tensor scalarMultiply(float scalar) const;
Tensor matmul(const Tensor& other) const;

// Reductions
Tensor sum(int dim = -1) const;
Tensor mean(int dim = -1) const;
float max() const;
float min() const;

// Utilities
Tensor reshape(const std::vector<size_t>& newShape) const;
Tensor transpose(size_t dim0, size_t dim1) const;
Tensor clone() const;
void fill(float value);
void fillRandom();
bool isShapeCompatible(const Tensor& other) const;
```

### Layer API

```cpp
// All layers inherit from Layer
class Layer {
public:
    virtual ~Layer() = default;
    
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& gradOutput) = 0;
    virtual std::string getName() const = 0;
    virtual std::vector<Tensor*> getParameters();
    virtual std::vector<Tensor> getGradients() const;
};
```

### Sequential API

```cpp
class Sequential {
public:
    void addLayer(std::shared_ptr<Layer> layer);
    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& gradOutput);
    size_t getNumLayers() const;
    std::vector<Tensor*> getParameters();
    std::vector<Tensor> getGradients() const;
};
```

### Loss Function API

```cpp
class CrossEntropyLoss {
public:
    float forward(const Tensor& predictions, const Tensor& targets);
    Tensor backward();
};
```

### Optimizer API

```cpp
class SGD {
public:
    SGD(float learning_rate, float momentum = 0.0f);
    void step(std::vector<Tensor*>& parameters, 
              const std::vector<Tensor>& gradients);
};
```

---

## Build & Testing

### Building

#### Fresh Build
```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cd build
make -j$(nproc)
```

#### Incremental Build
```bash
cd build
make -j$(nproc)
```

#### Build Types
```bash
# Debug (with symbols, no optimization)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug

# Release (optimized, no symbols)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# RelWithDebInfo (optimized with symbols)
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
```

### Running Tests

#### All Tests
```bash
cd build
make test
```

#### Individual Tests
```bash
./build/bin/test_tensor
./build/bin/test_conv2d
./build/bin/test_relu
./build/bin/test_maxpool2d
./build/bin/test_linear
./build/bin/test_training
./build/bin/test_trainer
./build/bin/test_metrics
./build/bin/test_loss
./build/bin/test_optim
./build/bin/test_integration
```

#### Verbose Test Output
```bash
cd build
./bin/test_tensor --verbose
```

### Compiler Flags

```cmake
# Applied globally
-Wall -Wextra -Wpedantic  # Enable all warnings
-std=c++20                # C++20 standard
-O3                       # Optimization (Release builds)
-Werror                   # Treat warnings as errors
```

---

## Troubleshooting

### Build Issues

#### "CMake not found"
```bash
# Install CMake
sudo apt install cmake  # Ubuntu/Debian
brew install cmake      # macOS
```

#### "C++20 not supported"
Update your compiler:
```bash
# Ubuntu
sudo apt install g++-11

# macOS
brew install gcc
```

#### "CMakeCache.txt directory is different"
```bash
# Regenerate build directory
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

### Runtime Issues

#### "Config file not found"
Ensure you're running from project root:
```bash
cd /path/to/analysis-project
./build/bin/train models/configs/cnn_config.json
```

#### "No such file: image.ppm"
Provide full path or place image in working directory:
```bash
./build/bin/predict /path/to/image.ppm
```

#### "Segmentation fault during training"
1. Check tensor shapes match layer expectations
2. Verify dataset is not empty
3. Run with debug build for more info:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
   gdb ./build/bin/train
   ```

### Common Errors

| Error | Cause | Solution |
|-------|-------|----------|
| `Tensor shape mismatch` | Layer input doesn't match output of previous layer | Verify architecture in config |
| `Division by zero` | Empty dataset or batch | Check dataset loading |
| `NaN in loss` | Numerical instability | Reduce learning rate |
| `Memory exhausted` | Dataset too large | Reduce batch size |

---

## Performance Tips

1. **Batch Size**: Larger batches (64-128) train faster but use more memory
2. **Learning Rate**: Start with 0.001, adjust if loss doesn't decrease
3. **Epochs**: Usually 20-50 sufficient; watch for overfitting
4. **Compilation**: Always use Release builds for performance
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   ```
5. **Parallelization**: Build uses all cores by default
   ```bash
   make -j$(nproc)
   ```

---

## Contributing

To contribute improvements:

1. Create a feature branch
2. Make changes following the code structure
3. Add tests for new functionality
4. Run full test suite
5. Update this documentation if needed

---

## References

- **C++ Standard**: [cppreference.com](https://en.cppreference.com)
- **CMake Guide**: [cmake.org](https://cmake.org)
- **Deep Learning Concepts**: "Deep Learning" by Goodfellow, Bengio, Courville

---

## Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review test files for usage examples
3. Check source code comments and docstrings
4. Run with debug build for detailed error messages

---

**Last Updated**: December 2026  
**Version**: 1.0.0  
**Maintainer**: Brain Tumor Detection Project Team
