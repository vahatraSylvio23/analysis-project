# Brain Tumor Detection CNN - API Reference

Quick API reference for all major classes and functions.

## Table of Contents

- [Tensor API](#tensor-api)
- [Layer API](#layer-api)
- [Sequential API](#sequential-api)
- [Loss Functions](#loss-functions)
- [Optimizers](#optimizers)
- [Trainer API](#trainer-api)
- [Metrics API](#metrics-api)
- [Dataset API](#dataset-api)
- [Utilities](#utilities)

---

## Tensor API

### Constructor

```cpp
#include "tensor/tensor.hpp"

// Create tensor with given shape
Tensor t({batch_size, height, width, channels});  // e.g., {32, 32, 32, 3}
```

### Properties

```cpp
// Get shape
const std::vector<size_t>& shape = t.shape();
// Returns: {32, 32, 32, 3}

// Get total number of elements
size_t total = t.size();
// Returns: 32 * 32 * 32 * 3 = 98304

// Get number of dimensions
size_t dims = t.ndim();
// Returns: 4
```

### Data Access

```cpp
// Get raw data pointer
float* data_ptr = t.data();
data_ptr[0] = 1.5f;

// Read-only access
const float* const_data = t.data();
float value = const_data[0];
```

### Initialization

```cpp
// Fill with constant value
t.fill(0.0f);  // All zeros
t.fill(1.0f);  // All ones

// Fill with random values in [-1, 1]
t.fillRandom();
```

### Element-wise Operations

```cpp
Tensor a({2, 3});
Tensor b({2, 3});

// Addition
Tensor c = a.add(b);

// Subtraction
Tensor d = a.subtract(b);

// Element-wise multiplication (Hadamard product)
Tensor e = a.multiply(b);

// Scalar multiplication
Tensor f = a.scalarMultiply(2.5f);

// In-place operations
a.addInPlace(b);            // a = a + b
a.scalarMultiplyInPlace(2.0f);  // a = a * 2
```

### Matrix Operations

```cpp
Tensor matrix1({3, 4});  // 3x4 matrix
Tensor matrix2({4, 5});  // 4x5 matrix

// Matrix multiplication
Tensor result = matrix1.matmul(matrix2);  // Result shape: {3, 5}
```

### Reduction Operations

```cpp
Tensor t({2, 3, 4});

// Sum along dimension
Tensor sum_all = t.sum();      // Sum all elements
Tensor sum_dim0 = t.sum(0);    // Sum along dim 0, shape: {3, 4}
Tensor sum_dim1 = t.sum(1);    // Sum along dim 1, shape: {2, 4}

// Mean along dimension
Tensor mean_all = t.mean();    // Mean of all elements
Tensor mean_dim0 = t.mean(0);  // Mean along dim 0

// Get min/max values
float max_val = t.max();
float min_val = t.min();
```

### Shape Manipulation

```cpp
Tensor t({32, 1024});

// Reshape to new shape
Tensor reshaped = t.reshape({32, 32, 32});  // Now shape: {32, 32, 32}

// Transpose dimensions
Tensor transposed = t.transpose(0, 1);  // Swap dims 0 and 1
// Original: {32, 1024} → Result: {1024, 32}
```

### Utilities

```cpp
// Clone (deep copy)
Tensor copy = t.clone();

// Check shape compatibility
bool compatible = t.isShapeCompatible(other);
```

---

## Layer API

### Base Layer Class

All layers inherit from `Layer` base class.

```cpp
#include "nn/layer.hpp"

class Layer {
public:
    virtual ~Layer() = default;
    
    // Forward pass: compute output from input
    virtual Tensor forward(const Tensor& input) = 0;
    
    // Backward pass: compute input gradients from output gradients
    virtual Tensor backward(const Tensor& gradOutput) = 0;
    
    // Get layer name for logging
    virtual std::string getName() const = 0;
    
    // Get trainable parameters (optional)
    virtual std::vector<Tensor*> getParameters();
    
    // Get gradients for parameters (optional)
    virtual std::vector<Tensor> getGradients() const;
};
```

### Convolution2D Layer

```cpp
#include "nn/conv2d.hpp"

// Constructor: Conv2D(in_channels, out_channels, kernel_size, stride, padding)
auto conv = std::make_shared<Conv2D>(3, 32, 3, 1, 1);
//  3 input channels (RGB)
//  32 output channels
//  3x3 convolution kernel
//  stride = 1 (move by 1 pixel)
//  padding = 1 (pad with 1 pixel border)

// Forward pass
Tensor input({batch_size, 32, 32, 3});  // BHWC format
Tensor output = conv->forward(input);   // Output shape: {batch, 32, 32, 32}

// Backward pass
Tensor grad_output({batch_size, 32, 32, 32});
Tensor grad_input = conv->backward(grad_output);  // Shape: {batch, 32, 32, 3}

// Get parameters (weights and biases)
auto params = conv->getParameters();
auto grads = conv->getGradients();
```

### ReLU Activation

```cpp
#include "nn/relu.hpp"

auto relu = std::make_shared<ReLU>();

// Forward: ReLU(x) = max(0, x)
Tensor input({batch_size, 128});
Tensor output = relu->forward(input);  // Same shape

// Backward: derivative is 1 if x > 0, else 0
Tensor grad_output({batch_size, 128});
Tensor grad_input = relu->backward(grad_output);  // Same shape

// ReLU has no trainable parameters
auto params = relu->getParameters();  // Empty vector
```

### MaxPool2D Layer

```cpp
#include "nn/maxpool2d.hpp"

// Constructor: MaxPool2D(kernel_size, stride)
auto pool = std::make_shared<MaxPool2D>(2, 2);
//  2x2 pooling window
//  stride = 2 (non-overlapping)

// Forward: take max over pooling windows
Tensor input({batch_size, 32, 32, 64});  // 32x32 spatial
Tensor output = pool->forward(input);    // 16x16 spatial ({batch, 16, 16, 64})

// Backward: route gradients to max positions
Tensor grad_output({batch_size, 16, 16, 64});
Tensor grad_input = pool->backward(grad_output);  // {batch, 32, 32, 64}
```

### Flatten Layer

```cpp
#include "nn/flatten.hpp"

auto flatten = std::make_shared<Flatten>();

// Forward: reshape (batch, C, H, W) → (batch, C*H*W)
Tensor input({batch_size, 64, 8, 8});
Tensor output = flatten->forward(input);  // {batch, 4096}

// Backward: reshape back
Tensor grad_output({batch_size, 4096});
Tensor grad_input = flatten->backward(grad_output);  // {batch, 64, 8, 8}
```

### Linear (Fully Connected) Layer

```cpp
#include "nn/linear.hpp"

// Constructor: Linear(in_features, out_features)
auto linear = std::make_shared<Linear>(4096, 128);
//  4096 input features
//  128 output features

// Forward: y = xW^T + b
Tensor input({batch_size, 4096});
Tensor output = linear->forward(input);  // {batch, 128}

// Backward: compute gradients
Tensor grad_output({batch_size, 128});
Tensor grad_input = linear->backward(grad_output);  // {batch, 4096}

// Get parameters: weight matrix and bias
auto params = linear->getParameters();     // [weight_tensor*, bias_tensor*]
auto grads = linear->getGradients();       // [weight_grad, bias_grad]
```

### Softmax Activation

```cpp
#include "nn/softmax.hpp"

auto softmax = std::make_shared<Softmax>();

// Forward: convert logits to probabilities
// softmax(x_i) = exp(x_i) / sum(exp(x))
Tensor logits({batch_size, 10});
Tensor probs = softmax->forward(logits);  // Values between 0-1, sum to 1

// Backward: compute gradient
Tensor grad_output({batch_size, 10});
Tensor grad_input = softmax->backward(grad_output);
```

---

## Sequential API

```cpp
#include "nn/sequential.hpp"

// Create sequential model
Sequential model;

// Add layers in order
model.addLayer(std::make_shared<Conv2D>(3, 32, 3, 1, 1));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<MaxPool2D>(2, 2));
model.addLayer(std::make_shared<Conv2D>(32, 64, 3, 1, 1));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<MaxPool2D>(2, 2));
model.addLayer(std::make_shared<Flatten>());
model.addLayer(std::make_shared<Linear>(4096, 128));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<Linear>(128, 10));
model.addLayer(std::make_shared<Softmax>());

// Forward pass
Tensor input({batch_size, 32, 32, 3});
Tensor output = model.forward(input);  // {batch, 10}

// Backward pass
Tensor grad_output({batch_size, 10});
Tensor grad_input = model.backward(grad_output);  // {batch, 32, 32, 3}

// Get number of layers
size_t num_layers = model.getNumLayers();  // 11

// Collect all parameters
std::vector<Tensor*> params = model.getParameters();

// Collect all gradients (same order as parameters)
std::vector<Tensor> grads = model.getGradients();
```

---

## Loss Functions

### CrossEntropyLoss

```cpp
#include "loss/cross_entropy.hpp"

CrossEntropyLoss loss;

// Forward pass: compute loss
// Expects: predictions from softmax (probabilities)
//          targets as one-hot encoded labels
Tensor predictions({batch_size, num_classes});  // Output from softmax
Tensor targets({batch_size, num_classes});      // One-hot labels

float loss_value = loss.forward(predictions, targets);
// Returns scalar loss value

// Backward pass: compute gradient w.r.t. predictions
Tensor grad = loss.backward();  // Shape: {batch_size, num_classes}

// Mathematical formula:
// L = -1/batch_size * Σ Σ (target_i,j * log(pred_i,j))
// where i is batch index, j is class index
```

---

## Optimizers

### SGD (Stochastic Gradient Descent)

```cpp
#include "optim/sgd.hpp"

// Constructor: SGD(learning_rate, momentum)
SGD optimizer(0.001f);           // Simple SGD, no momentum
SGD optimizer(0.001f, 0.9f);     // SGD with momentum

// Update parameters using gradients
std::vector<Tensor*> params = model.getParameters();
std::vector<Tensor> grads = model.getGradients();

optimizer.step(params, grads);

// Update rule (without momentum):
// param_new = param - lr * gradient

// Update rule (with momentum):
// v = momentum * v - lr * gradient
// param_new = param + v
```

---

## Trainer API

```cpp
#include "training/trainer.hpp"

// Constructor: Trainer(model, loss_fn, optimizer)
Sequential model;
CrossEntropyLoss loss;
SGD optimizer(0.001f);

Trainer trainer(&model, &loss, &optimizer);

// Train on a single batch
struct Batch {
    Tensor features;  // {batch_size, ...}
    Tensor labels;    // {batch_size, num_classes}
};

Batch batch;
float batch_loss = trainer.trainOnBatch(batch);

// Evaluate on dataset
std::vector<Batch> test_batches;
TrainingMetrics metrics = trainer.evaluate(test_batches);

// Access metrics
std::cout << "Accuracy: " << metrics.accuracy << std::endl;
std::cout << "Precision: " << metrics.precision << std::endl;
std::cout << "Recall: " << metrics.recall << std::endl;
std::cout << "F1-Score: " << metrics.f1_score << std::endl;
```

---

## Metrics API

```cpp
#include "training/metrics.hpp"

struct TrainingMetrics {
    float loss;        // Cross-entropy loss
    float accuracy;    // TP / (TP + FP + FN + TN)
    float precision;   // TP / (TP + FP)
    float recall;      // TP / (TP + FN)
    float f1_score;    // 2 * (precision * recall) / (precision + recall)
};

// Compute metrics from predictions and targets
TrainingMetrics metrics;
metrics.loss = 2.3f;
metrics.accuracy = 0.85f;
metrics.precision = 0.82f;
metrics.recall = 0.88f;
metrics.f1_score = 0.85f;
```

---

## Dataset API

```cpp
#include "data/dataset.hpp"

// Create dataset from directory
Dataset dataset("path/to/dataset", 32);  // Load 32x32 images

// Or create synthetic dataset
Dataset synthetic(num_samples, num_classes);  // 1000 samples, 10 classes

// Split into train/validation/test sets
auto [train_set, val_set, test_set] = dataset.splitInto(0.7f, 0.15f);
// train: 70%, val: 15%, test: 15%

// Get dataset size
size_t size = train_set.getSize();

// Get all batches
std::vector<Batch> batches = train_set.getAllBatches(batch_size);  // batch_size=32

// Image loader (utility)
#include "data/image_loader.hpp"
Tensor image = ImageLoader::loadImage("path/to/image.ppm");

// Image preprocessor (utility)
#include "data/image_preprocessor.hpp"
Tensor processed = ImagePreprocessor::normalize(image);  // Normalize to [0, 1]
```

---

## Utilities

### Logger

```cpp
#include "utils/logger.hpp"

Logger::info("Training started");
Logger::warning("Learning rate is very high");
Logger::error("Failed to load model");

// Output format:
// [INFO] Training started
// [WARNING] Learning rate is very high
// [ERROR] Failed to load model
```

### Configuration

```cpp
#include "utils/config.hpp"

std::cout << Config::PROJECT_NAME << std::endl;  // "Brain Tumor Detection CNN"
std::cout << Config::VERSION << std::endl;       // "1.0.0"
```

---

## Usage Examples

### Example 1: Creating a Simple Model

```cpp
#include "nn/sequential.hpp"
#include "nn/linear.hpp"
#include "nn/relu.hpp"
#include "tensor/tensor.hpp"

Sequential model;
model.addLayer(std::make_shared<Linear>(10, 32));
model.addLayer(std::make_shared<ReLU>());
model.addLayer(std::make_shared<Linear>(32, 5));

// Inference
Tensor input({1, 10});
input.fillRandom();
Tensor output = model.forward(input);  // Shape: {1, 5}
```

### Example 2: Training Loop

```cpp
#include "training/trainer.hpp"
#include "loss/cross_entropy.hpp"
#include "optim/sgd.hpp"

Sequential model;  // Assume model is built

CrossEntropyLoss loss;
SGD optimizer(0.001f);
Trainer trainer(&model, &loss, &optimizer);

// Assume batches are prepared
std::vector<Batch> train_batches;

for (int epoch = 0; epoch < num_epochs; ++epoch) {
    for (auto& batch : train_batches) {
        float batch_loss = trainer.trainOnBatch(batch);
        std::cout << "Loss: " << batch_loss << std::endl;
    }
}
```

### Example 3: Evaluation

```cpp
std::vector<Batch> test_batches;
TrainingMetrics metrics = trainer.evaluate(test_batches);

std::cout << "Accuracy: " << metrics.accuracy << std::endl;
std::cout << "Precision: " << metrics.precision << std::endl;
std::cout << "Recall: " << metrics.recall << std::endl;
std::cout << "F1-Score: " << metrics.f1_score << std::endl;
```

---

## Common Patterns

### Pattern 1: Forward Pass Only (Inference)

```cpp
Tensor input = ...;
Tensor output = model.forward(input);

// Get prediction
int predicted_class = 0;
float max_prob = -1e9f;
for (int i = 0; i < num_classes; ++i) {
    if (output.data()[i] > max_prob) {
        max_prob = output.data()[i];
        predicted_class = i;
    }
}
```

### Pattern 2: Training Step

```cpp
// Forward pass
Tensor predictions = model.forward(batch.features);

// Compute loss
float loss_value = loss.forward(predictions, batch.labels);

// Backward pass
Tensor grad_output = loss.backward();
model.backward(grad_output);

// Update parameters
auto params = model.getParameters();
auto grads = model.getGradients();
optimizer.step(params, grads);
```

### Pattern 3: Batch Processing

```cpp
auto batches = dataset.getAllBatches(32);
for (auto& batch : batches) {
    Tensor output = model.forward(batch.features);
    // Process output...
}
```

---

## Tips & Best Practices

1. **Shape Management**: Always verify tensor shapes between layers
   ```cpp
   std::cout << "Shape: ";
   for (auto s : output.shape()) std::cout << s << " ";
   std::cout << std::endl;
   ```

2. **Memory Management**: Use `shared_ptr` for layers
   ```cpp
   auto layer = std::make_shared<Linear>(100, 50);
   ```

3. **Error Checking**: Check data validity
   ```cpp
   if (predictions.size() == 0) throw std::runtime_error("Empty output");
   ```

4. **Learning Rate**: Start with 0.001 and adjust based on loss trend
   ```cpp
   SGD optimizer(0.001f);  // Good default
   ```

5. **Batch Size**: Typical values are 32, 64, 128
   ```cpp
   auto batches = dataset.getAllBatches(32);
   ```

---

**Last Updated**: December 2026
