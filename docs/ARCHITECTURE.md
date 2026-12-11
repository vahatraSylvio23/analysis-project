# Brain Tumor Detection CNN - Architecture Deep Dive

Comprehensive technical analysis of the project architecture, design patterns, and implementation details.

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Component Design](#component-design)
3. [Data Flow](#data-flow)
4. [Design Patterns](#design-patterns)
5. [Memory Management](#memory-management)
6. [Tensor Operations](#tensor-operations)
7. [Neural Network Pipeline](#neural-network-pipeline)
8. [Training Mechanics](#training-mechanics)
9. [Extension Points](#extension-points)

---

## System Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      APPLICATION LAYER                         │
│   ┌──────────────┬───────────────┬──────────────┐              │
│   │ train.cpp    │ evaluate.cpp  │ predict.cpp  │              │
│   └──────────────┴───────────────┴──────────────┘              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      MODEL LAYER                               │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │          Sequential Model Container                    │  │
│   │  ┌───────────────────────────────────────────────────┐ │  │
│   │  │ Layer 1: Conv2D   │  Layer 2: ReLU  │ Layer 3: ... │ │  │
│   │  └───────────────────────────────────────────────────┘ │  │
│   └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   TRAINING/INFERENCE LAYER                      │
│   ┌──────────────┬───────────────┬──────────────┐              │
│   │ Trainer      │ Loss Function │ Optimizer    │              │
│   │              │               │              │              │
│   │ • Forward    │ CrossEntropy  │ SGD (w/      │              │
│   │ • Backward   │ Loss          │ momentum)    │              │
│   │ • Evaluate   │               │              │              │
│   │ • Checkpoint │               │              │              │
│   └──────────────┴───────────────┴──────────────┘              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      CORE LAYER                                 │
│   ┌──────────────┬──────────────┬──────────────┐              │
│   │ Tensor       │ Metrics      │ Dataset      │              │
│   │              │              │              │              │
│   │ Multi-dim    │ • Accuracy   │ • Loading    │              │
│   │ operations   │ • Precision  │ • Splitting  │              │
│   │              │ • Recall     │ • Batching   │              │
│   │              │ • F1-Score   │              │              │
│   └──────────────┴──────────────┴──────────────┘              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    UTILITY LAYER                                │
│   ┌──────────────┬──────────────┬──────────────┐              │
│   │ Logger       │ Config       │ Image Loader │              │
│   │              │              │              │              │
│   │ Logging      │ JSON parsing │ PPM/PNG      │              │
│   │              │              │ loading      │              │
│   └──────────────┴──────────────┴──────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

### Directory Organization

```
btd_core (Static Library)
├── Tensor Operations
│   └── src/tensor/tensor.cpp
├── Neural Network Layers
│   ├── src/nn/conv2d.cpp
│   ├── src/nn/relu.cpp
│   ├── src/nn/maxpool2d.cpp
│   ├── src/nn/flatten.cpp
│   ├── src/nn/linear.cpp
│   ├── src/nn/softmax.cpp
│   └── src/nn/sequential.cpp
├── Loss & Optimization
│   ├── src/loss/cross_entropy.cpp
│   └── src/optim/sgd.cpp
├── Training Infrastructure
│   ├── src/training/trainer.cpp
│   └── src/training/metrics.cpp
└── Data & Utilities
    ├── src/data/dataset.cpp
    ├── src/data/image_loader.cpp
    ├── src/data/image_preprocessor.cpp
    └── src/utils/logger.cpp

Executables (using btd_core)
├── train (app/train.cpp)
├── predict (app/predict.cpp)
└── evaluate (app/evaluate.cpp)

Tests (using btd_core)
├── test_tensor.cpp
├── test_conv2d.cpp
├── test_relu.cpp
├── test_maxpool2d.cpp
├── test_linear.cpp
├── test_training.cpp
├── test_trainer.cpp
├── test_metrics.cpp
├── test_loss.cpp
├── test_optim.cpp
└── test_integration.cpp
```

---

## Component Design

### 1. Tensor Class

**Purpose**: Core data structure for all numerical operations

**Design Decisions**:
- **Storage**: `std::vector<float>` for memory efficiency
- **Shape**: `std::vector<size_t>` for flexibility (supports any number of dimensions)
- **Indexing**: Row-major order (C-style) for cache locality

**Key Methods**:
```cpp
// Creation and properties
Tensor(shape)         // Constructor with shape vector
shape()              // Get dimensions
size()               // Total number of elements
ndim()               // Number of dimensions

// Element-wise operations
add(other)           // Element-wise addition
multiply(other)      // Element-wise multiplication
scalarMultiply(s)    // Scalar multiplication

// Matrix operations
matmul(other)        // Matrix multiplication (2D tensors)

// Reductions
sum(dim)             // Sum along dimension
mean(dim)            // Mean along dimension
max()                // Maximum value

// Shape manipulation
reshape(newShape)    // Reshape to new shape
transpose(d1, d2)    // Transpose two dimensions
```

**Internal Implementation**:
```
Physical Memory:
[e00 e01 e02 ... e0n | e10 e11 e12 ... e1n | ... | em0 em1 em2 ... emn]

Indexing (Row-major):
index = i * stride[0] + j * stride[1] + k * stride[2]
```

### 2. Layer Hierarchy

**Base Class: Layer**
```cpp
class Layer {
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& gradOutput) = 0;
    virtual std::string getName() const = 0;
    virtual std::vector<Tensor*> getParameters();
    virtual std::vector<Tensor> getGradients() const;
};
```

**Layer Types**:

#### Conv2D (Convolutional Layer)
- **Operation**: Applies 2D convolution kernel to input
- **Parameters**: Weights (kernel), Biases
- **Forward**: Convolves input with learnable kernel
- **Backward**: Computes gradients for weights, biases, and input

#### ReLU (Activation)
- **Operation**: max(0, x) element-wise
- **Parameters**: None
- **Forward**: Returns positive values as-is, zeros negatives
- **Backward**: Routes gradients only to positive inputs

#### MaxPool2D (Pooling)
- **Operation**: Takes maximum over sliding windows
- **Parameters**: None
- **Forward**: Downsamples spatial dimensions
- **Backward**: Routes gradients to max positions only

#### Flatten (Reshape)
- **Operation**: Flattens multi-dimensional to 1D
- **Parameters**: None
- **Forward**: Reshape (batch, C, H, W) → (batch, C*H*W)
- **Backward**: Reshape gradient back to original shape

#### Linear (Fully Connected)
- **Operation**: Matrix multiplication + bias
- **Parameters**: Weight matrix, Biases
- **Forward**: y = xW^T + b
- **Backward**: Computes gradients for all parameters and input

#### Softmax (Activation)
- **Operation**: Converts logits to probabilities
- **Parameters**: None
- **Forward**: softmax(x_i) = exp(x_i) / Σ exp(x)
- **Backward**: Jacobian of softmax

### 3. Sequential Model

**Purpose**: Chains layers sequentially for forward/backward propagation

**Design**:
- Uses `std::vector<std::shared_ptr<Layer>>` to store layers
- Layers maintain no interdependencies
- Forward pass: layer 1 → layer 2 → ... → layer N
- Backward pass: layer N → layer N-1 → ... → layer 1

**Key Methods**:
```cpp
class Sequential {
    void addLayer(std::shared_ptr<Layer> layer);     // Add layer to chain
    Tensor forward(const Tensor& input);             // Forward pass
    Tensor backward(const Tensor& gradOutput);       // Backward pass
    std::vector<Tensor*> getParameters();            // Collect all parameters
    std::vector<Tensor> getGradients() const;        // Collect all gradients
};
```

### 4. Loss Function

**CrossEntropyLoss**:
```
Mathematical Formula:
L = -1/N * Σ_i Σ_j (target_ij * log(pred_ij))

Where:
- N: batch size
- i: batch index
- j: class index
- target_ij: 1 if j is true class, 0 otherwise (one-hot)
- pred_ij: predicted probability for class j
```

**Implementation**:
```cpp
class CrossEntropyLoss {
    float forward(predictions, targets);  // Compute loss
    Tensor backward();                    // Compute gradients
};
```

### 5. Optimizer

**SGD with Optional Momentum**:
```
Update Rule (without momentum):
param_new = param - lr * gradient

Update Rule (with momentum):
velocity = momentum * velocity - lr * gradient
param_new = param + velocity
```

**Implementation**:
```cpp
class SGD {
    SGD(float lr, float momentum = 0.0);
    void step(parameters, gradients);     // Update all parameters
};
```

### 6. Trainer

**Responsibilities**:
- Orchestrates forward pass
- Computes loss
- Orchestrates backward pass
- Calls optimizer to update parameters
- Tracks metrics

**Key Methods**:
```cpp
class Trainer {
    float trainOnBatch(batch);            // Single batch training
    TrainingMetrics evaluate(batches);    // Full evaluation
};
```

---

## Data Flow

### Training Loop Data Flow

```
Input Batch
    ↓
┌─────────────────────────────────────────┐
│ Forward Pass (Sequential.forward)       │
├─────────────────────────────────────────┤
│ Layer 1: Conv2D                         │
│  Input:  {B, 32, 32, 3}                 │
│  Output: {B, 32, 32, 32}                │
│           ↓                              │
│ Layer 2: ReLU                           │
│  Input:  {B, 32, 32, 32}                │
│  Output: {B, 32, 32, 32}                │
│           ↓                              │
│ Layer 3: MaxPool2D                      │
│  Input:  {B, 32, 32, 32}                │
│  Output: {B, 32, 16, 16}  [Downsampled]│
│           ↓                              │
│ ... (more layers)                       │
│           ↓                              │
│ Layer 11: Softmax                       │
│  Input:  {B, 10}                        │
│  Output: {B, 10}  [Probabilities]       │
└─────────────────────────────────────────┘
    ↓
Predictions {B, 10}
    ↓
┌─────────────────────────────────────────┐
│ Loss Computation (CrossEntropyLoss)     │
├─────────────────────────────────────────┤
│ Input: Predictions, Targets             │
│ Compute: L = -Σ(target * log(pred))     │
│ Output: Scalar loss value               │
└─────────────────────────────────────────┘
    ↓
Loss Value + Gradient
    ↓
┌─────────────────────────────────────────┐
│ Backward Pass (Sequential.backward)     │
├─────────────────────────────────────────┤
│ Layer 11: Softmax.backward              │
│  Input Grad:  {B, 10}                   │
│  Output Grad: {B, 10}                   │
│           ↓                              │
│ Layer 10: Linear.backward               │
│  Input Grad:  {B, 10}                   │
│  Output Grad: {B, 128}                  │
│  Param Grads: [W_grad, b_grad]          │
│           ↓                              │
│ ... (more layers)                       │
│           ↓                              │
│ Layer 1: Conv2D.backward                │
│  Input Grad:  {B, 32, 32, 32}           │
│  Output Grad: {B, 32, 32, 3}            │
│  Param Grads: [kernel_grad, bias_grad]  │
└─────────────────────────────────────────┘
    ↓
All Parameter Gradients Computed
    ↓
┌─────────────────────────────────────────┐
│ Parameter Update (SGD.step)             │
├─────────────────────────────────────────┤
│ For each parameter:                     │
│   param = param - lr * gradient          │
│                                         │
│ Or with momentum:                       │
│   v = momentum * v - lr * gradient       │
│   param = param + v                     │
└─────────────────────────────────────────┘
    ↓
Updated Parameters
```

### Inference Data Flow

```
Input Image {1, 32, 32, 3}
    ↓
┌─────────────────────────────────────────┐
│ Forward Pass ONLY                       │
│ (No backward, no gradient computation)  │
├─────────────────────────────────────────┤
│ Layer 1-11: Conv, ReLU, Pool, Linear    │
│ Output: {1, 10} probabilities           │
└─────────────────────────────────────────┘
    ↓
Probabilities {1, 10}
    ↓
ArgMax → Predicted Class Index
    ↓
Predicted Class + Confidence
```

---

## Design Patterns

### 1. Strategy Pattern

**Loss Functions and Optimizers**:
```cpp
// Different loss strategies
class Loss { virtual float forward(...) = 0; };
class CrossEntropyLoss : public Loss { ... };
// Easy to add: MSELoss, NLLLoss, etc.

// Different optimizer strategies
class Optimizer { virtual void step(...) = 0; };
class SGD : public Optimizer { ... };
// Easy to add: Adam, RMSprop, etc.
```

### 2. Builder Pattern

**Model Construction**:
```cpp
Sequential model;
model.addLayer(std::make_shared<Conv2D>(...));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<MaxPool2D>(...));
// Flexible model construction
```

### 3. Factory Pattern

**Layer Creation from Config**:
```cpp
Sequential buildModelFromConfig(const JsonConfig& cfg) {
    Sequential model;
    for (auto& layer_def : cfg.layers) {
        if (layer_def.type == "conv2d") {
            model.addLayer(std::make_shared<Conv2D>(...));
        } else if (layer_def.type == "relu") {
            model.addLayer(std::make_shared<ReLU>());
        }
        // Easy to extend with new layer types
    }
    return model;
}
```

### 4. Template Method Pattern

**Training Loop Template**:
```cpp
// Generic training template
void trainEpoch(trainer, batches) {
    for (auto& batch : batches) {
        forward(batch);      // Template step
        computeLoss();       // Template step
        backward();          // Template step
        updateParams();      // Template step
    }
}
// Customizable at each step
```

### 5. RAII (Resource Acquisition Is Initialization)

**Memory Management**:
```cpp
// Tensor automatically manages its memory
class Tensor {
    std::vector<float> mData;  // Automatic cleanup
};

// Layers use shared_ptr for automatic lifetime management
std::vector<std::shared_ptr<Layer>> layers;
// No manual delete needed
```

---

## Memory Management

### Tensor Memory Layout

```
Tensor Shape: {2, 3, 4}  // 2D×3H×4W

Physical Memory (Row-Major):
┌─────────────────────────────────────────────────────┐
│ 0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15 | ...  │
└─────────────────────────────────────────────────────┘
  ↑       ↑         ↑           ↑
  Row 0   Row 1     Row 2       ...

Access Pattern:
tensor.data()[i*stride[0] + j*stride[1] + k*stride[2]]
= tensor.data()[i*12 + j*4 + k]
```

### Layer Parameter Allocation

**Conv2D Layer**:
```
Kernel Shape: {out_channels, in_channels, kernel_h, kernel_w}
              {32, 3, 3, 3}

Bias Shape: {out_channels}
            {32}

Memory:
Kernel: 32 * 3 * 3 * 3 * 4 bytes = 3,456 bytes
Bias:   32 * 4 bytes = 128 bytes
Total:  3,584 bytes per Conv2D layer
```

**Linear Layer**:
```
Weight Shape: {out_features, in_features}
              {128, 4096}

Bias Shape: {out_features}
            {128}

Memory:
Weight: 128 * 4096 * 4 bytes = 2,097,152 bytes (≈2 MB)
Bias:   128 * 4 bytes = 512 bytes
Total:  ≈2 MB per Linear layer
```

### Model Total Memory

**11-Layer CNN**:
```
Conv2D (3→32):      3×32×3×3 + 32 = 2,912 params
ReLU:               0 params
MaxPool2D:          0 params
Conv2D (32→64):     32×64×3×3 + 64 = 18,496 params
ReLU:               0 params
MaxPool2D:          0 params
Flatten:            0 params
Linear (4096→128):  4096×128 + 128 = 524,416 params
ReLU:               0 params
Linear (128→10):    128×10 + 10 = 1,290 params
Softmax:            0 params
─────────────────────────────────────
Total:              547,114 parameters
Memory (fp32):      547,114 × 4 bytes ≈ 2.2 MB

Plus:
- Activation outputs during forward: ~5 MB per batch
- Gradients during backward: ~5 MB per batch
- Total runtime (batch_size=32): ~12-15 MB
```

---

## Tensor Operations

### Element-Wise Operations

```cpp
// Addition: element-by-element
result[i][j] = a[i][j] + b[i][j]

// Multiplication: Hadamard product
result[i][j] = a[i][j] * b[i][j]

// Scalar multiplication
result[i][j] = a[i][j] * scalar
```

### Matrix Multiplication

```cpp
// C = A * B  (for 2D matrices)
// A: (m, k), B: (k, n)
// C: (m, n)

for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
        for (int p = 0; p < k; ++p) {
            C[i][j] += A[i][p] * B[p][j];
        }
    }
}
```

### Reduction Operations

```cpp
// Sum along dimension d
// If input shape {2, 3, 4} and d=1
// Output shape {2, 4}

for (int i = 0; i < 2; ++i) {
    for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 3; ++j) {
            result[i][k] += input[i][j][k];
        }
    }
}
```

---

## Neural Network Pipeline

### Forward Pass Algorithm

```
procedure ForwardPass(input):
    activation = input
    for each layer in model.layers:
        activation = layer.forward(activation)
    return activation
```

### Backward Pass Algorithm

```
procedure BackwardPass(loss_gradient):
    grad = loss_gradient
    for each layer in reverse(model.layers):
        grad = layer.backward(grad)
        if layer has parameters:
            accumulate gradients for all parameters
    return grad
```

### Convolution Forward

```
procedure Conv2DForward(input, kernel, stride, padding):
    output_height = (input_height + 2*padding - kernel_height) / stride + 1
    output_width = (input_width + 2*padding - kernel_width) / stride + 1
    
    for each output position (i, j):
        for each output channel c:
            value = 0
            for each kernel position (ki, kj):
                for each input channel d:
                    ih = i*stride + ki - padding
                    jw = j*stride + kj - padding
                    if ih, jw in bounds:
                        value += input[ih][jw][d] * kernel[c][d][ki][kj]
            output[i][j][c] = value + bias[c]
```

---

## Training Mechanics

### Single Training Iteration

```
Input:  Batch data, Model, Loss function, Optimizer

Step 1: Forward Pass
        predictions = model.forward(batch_data)

Step 2: Loss Computation
        loss = loss_fn.forward(predictions, batch_targets)

Step 3: Gradient Computation
        output_gradient = loss_fn.backward()
        model.backward(output_gradient)

Step 4: Parameter Update
        for each layer:
            params = layer.getParameters()
            grads = layer.getGradients()
            optimizer.step(params, grads)

Output: Updated model, Loss value, Gradients

Repeat for all batches in epoch.
```

### Momentum Update Rule

```
Without momentum (vanilla SGD):
param_new = param - lr * gradient

With momentum (accelerated SGD):
velocity = β * velocity - lr * gradient
param_new = param + velocity

Where:
- β: momentum coefficient (typically 0.9)
- velocity: accumulated gradient direction
- Effect: Faster convergence, smoother optimization
```

---

## Extension Points

### Adding a New Layer Type

**Steps**:
1. Create header: `include/nn/mynewlayer.hpp`
2. Inherit from `Layer` base class
3. Implement `forward()` and `backward()`
4. Implement `getName()`, `getParameters()`, `getGradients()`
5. Add implementation file: `src/nn/mynewlayer.cpp`
6. Add to CMakeLists.txt
7. Add factory support in model builder
8. Add unit tests

### Adding a New Loss Function

**Steps**:
1. Create header: `include/loss/mynewloss.hpp`
2. Implement `forward(predictions, targets)` → loss value
3. Implement `backward()` → gradient tensor
4. Use in Trainer

### Adding a New Optimizer

**Steps**:
1. Create header: `include/optim/mynewoptimizer.hpp`
2. Implement `step(parameters, gradients)` for parameter update
3. Use in Trainer initialization

### Extending Dataset Support

**Steps**:
1. Add image format support in `ImageLoader`
2. Add preprocessing pipeline in `ImagePreprocessor`
3. Add data augmentation techniques
4. Update `Dataset` class for new data sources

---

## Performance Considerations

### Optimization Techniques

1. **Batch Processing**: Vectorize operations using batches
2. **Memory Layout**: Row-major for cache efficiency
3. **Lazy Evaluation**: Avoid unnecessary computations
4. **In-Place Operations**: Reduce memory allocations

### Computational Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Conv2D Forward | O(B×K²×H×W×C_in×C_out) | B: batch, K: kernel size |
| Linear Forward | O(B×N_in×N_out) | N: features |
| Matrix Multiply | O(m×k×n) | Standard MM complexity |
| Softmax | O(B×C) | B: batch, C: classes |
| Cross-Entropy | O(B×C) | Per-element operation |

### Memory Complexity

| Component | Size | Notes |
|-----------|------|-------|
| Model Parameters | ~2.2 MB | 547k float32 params |
| Batch Activations | ~5 MB | 32-sample batch |
| Gradients | ~5 MB | Backward pass |
| Total (Runtime) | ~12-15 MB | Reasonable for embedded |

---

## Concurrency & Thread Safety

**Current Implementation**: Single-threaded

**Thread Safety**:
- No static global state (exception-safe)
- Each thread can create independent models
- Dataset loading is not thread-safe

**Future Improvements**:
- Multi-threaded batch processing
- Parallel layer computations
- Thread-safe dataset streaming

---

## Error Handling

### Strategy

```cpp
// Validation checks
if (input.shape() != expected_shape) {
    throw std::invalid_argument("Shape mismatch");
}

// Numerical stability
if (std::isnan(loss_value)) {
    throw std::runtime_error("NaN in loss");
}

// Resource errors
if (!file.is_open()) {
    Logger::warning("Could not open file");
    // Graceful degradation with defaults
}
```

---

## Code Quality Standards

### Naming Conventions

```cpp
// Classes: PascalCase
class ConvolutionalLayer { };

// Methods: camelCase
void forward();
void backward();

// Variables: snake_case
int batch_size;
float learning_rate;

// Constants: UPPER_SNAKE_CASE
const float PI = 3.14159f;
```

### Documentation

```cpp
/**
 * @brief Applies convolution to input tensor
 * @param input Input tensor shape (B, H, W, C_in)
 * @param kernel Convolution kernel shape (out_c, in_c, kh, kw)
 * @return Output tensor shape (B, H_out, W_out, C_out)
 */
Tensor convolve2D(const Tensor& input, const Tensor& kernel);
```

---

## Testing Strategy

### Unit Tests

```cpp
// Test individual components
TEST(TensorTest, Addition) { }
TEST(Conv2DTest, ForwardPass) { }
TEST(ReLUTest, BackwardPass) { }
```

### Integration Tests

```cpp
// Test component interactions
TEST(SequentialTest, CompleteForwardBackward) { }
TEST(TrainerTest, TrainOnBatch) { }
```

### Performance Tests

```cpp
// Benchmark operations
TEST(PerformanceTest, Conv2DSpeed) { }
TEST(PerformanceTest, MatrixMultiply) { }
```

---

## Future Architecture Improvements

1. **GPU Support**: CUDA/OpenCL for accelerated computation
2. **Mixed Precision**: fp16 for memory efficiency
3. **Quantization**: 8-bit weights for model compression
4. **Distributed Training**: Multi-GPU/multi-node support
5. **Dynamic Graphs**: Support for variable-length sequences
6. **Just-In-Time Compilation**: Runtime optimization

---

**Last Updated**: December 2026
