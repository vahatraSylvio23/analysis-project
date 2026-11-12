#include "tensor/tensor.hpp"
#include <stdexcept>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <random>

namespace btd {

Tensor::Tensor(const std::vector<size_t>& shape) 
    : mShape(shape), mData(calculateSize()) {
}

const std::vector<size_t>& Tensor::shape() const {
    return mShape;
}

size_t Tensor::size() const {
    return mData.size();
}

size_t Tensor::ndim() const {
    return mShape.size();
}

float* Tensor::data() {
    return mData.data();
}

const float* Tensor::data() const {
    return mData.data();
}

size_t Tensor::calculateSize() const {
    if (mShape.empty()) {
        throw std::invalid_argument("Tensor shape cannot be empty");
    }
    return std::accumulate(mShape.begin(), mShape.end(), 
                          static_cast<size_t>(1), 
                          std::multiplies<size_t>());
}

// =====================
// BASIC OPERATIONS
// =====================

void Tensor::fill(float value) {
    std::fill(mData.begin(), mData.end(), value);
}

void Tensor::fillRandom() {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (auto& elem : mData) {
        elem = dis(gen);
    }
}

Tensor Tensor::reshape(const std::vector<size_t>& newShape) const {
    size_t newSize = std::accumulate(newShape.begin(), newShape.end(),
                                     static_cast<size_t>(1),
                                     std::multiplies<size_t>());
    if (newSize != size()) {
        throw std::invalid_argument("Cannot reshape: size mismatch");
    }
    
    Tensor result(newShape);
    std::copy(mData.begin(), mData.end(), result.mData.begin());
    return result;
}

size_t Tensor::getLinearIndex(const std::vector<size_t>& indices) const {
    if (indices.size() != mShape.size()) {
        throw std::invalid_argument("Index dimension mismatch");
    }
    
    size_t index = 0;
    size_t multiplier = 1;
    for (int i = static_cast<int>(mShape.size()) - 1; i >= 0; --i) {
        if (indices[i] >= mShape[i]) {
            throw std::out_of_range("Index out of bounds");
        }
        index += indices[i] * multiplier;
        multiplier *= mShape[i];
    }
    return index;
}

std::vector<size_t> Tensor::getMultiDimIndex(size_t linearIndex) const {
    std::vector<size_t> indices(mShape.size());
    for (int i = static_cast<int>(mShape.size()) - 1; i >= 0; --i) {
        indices[i] = linearIndex % mShape[i];
        linearIndex /= mShape[i];
    }
    return indices;
}

Tensor Tensor::transpose(size_t dim0, size_t dim1) const {
    if (dim0 >= mShape.size() || dim1 >= mShape.size()) {
        throw std::invalid_argument("Dimension index out of bounds");
    }
    
    std::vector<size_t> newShape = mShape;
    std::swap(newShape[dim0], newShape[dim1]);
    Tensor result(newShape);
    
    for (size_t i = 0; i < size(); ++i) {
        auto indices = getMultiDimIndex(i);
        std::swap(indices[dim0], indices[dim1]);
        size_t newIndex = result.getLinearIndex(indices);
        result.mData[newIndex] = mData[i];
    }
    
    return result;
}

// =====================
// ELEMENT-WISE OPERATIONS
// =====================

bool Tensor::isShapeCompatible(const Tensor& other) const {
    return mShape == other.mShape;
}

Tensor Tensor::add(const Tensor& other) const {
    if (!isShapeCompatible(other)) {
        throw std::invalid_argument("Tensor shapes are incompatible for addition");
    }
    
    Tensor result(mShape);
    for (size_t i = 0; i < mData.size(); ++i) {
        result.mData[i] = mData[i] + other.mData[i];
    }
    return result;
}

Tensor Tensor::subtract(const Tensor& other) const {
    if (!isShapeCompatible(other)) {
        throw std::invalid_argument("Tensor shapes are incompatible for subtraction");
    }
    
    Tensor result(mShape);
    for (size_t i = 0; i < mData.size(); ++i) {
        result.mData[i] = mData[i] - other.mData[i];
    }
    return result;
}

Tensor Tensor::multiply(const Tensor& other) const {
    if (!isShapeCompatible(other)) {
        throw std::invalid_argument("Tensor shapes are incompatible for multiplication");
    }
    
    Tensor result(mShape);
    for (size_t i = 0; i < mData.size(); ++i) {
        result.mData[i] = mData[i] * other.mData[i];
    }
    return result;
}

Tensor Tensor::scalarMultiply(float scalar) const {
    Tensor result(mShape);
    for (size_t i = 0; i < mData.size(); ++i) {
        result.mData[i] = mData[i] * scalar;
    }
    return result;
}

void Tensor::addInPlace(const Tensor& other) {
    if (!isShapeCompatible(other)) {
        throw std::invalid_argument("Tensor shapes are incompatible for in-place addition");
    }
    
    for (size_t i = 0; i < mData.size(); ++i) {
        mData[i] += other.mData[i];
    }
}

void Tensor::scalarMultiplyInPlace(float scalar) {
    for (auto& elem : mData) {
        elem *= scalar;
    }
}

// =====================
// MATRIX OPERATIONS
// =====================

Tensor Tensor::matmul(const Tensor& other) const {
    if (ndim() != 2 || other.ndim() != 2) {
        throw std::invalid_argument("Matrix multiplication requires 2D tensors");
    }
    
    size_t rows = mShape[0];
    size_t cols_this = mShape[1];
    size_t cols_other = other.mShape[1];
    
    if (cols_this != other.mShape[0]) {
        throw std::invalid_argument("Matrix dimensions incompatible for multiplication");
    }
    
    Tensor result({rows, cols_other});
    result.fill(0.0f);
    
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols_other; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < cols_this; ++k) {
                sum += mData[i * cols_this + k] * other.mData[k * cols_other + j];
            }
            result.mData[i * cols_other + j] = sum;
        }
    }
    
    return result;
}

// =====================
// REDUCTION OPERATIONS
// =====================

Tensor Tensor::sum(int dim) const {
    if (dim == -1) {
        // Sum all elements
        Tensor result({1});
        float sum = 0.0f;
        for (float val : mData) {
            sum += val;
        }
        result.mData[0] = sum;
        return result;
    }
    
    if (dim < 0 || dim >= static_cast<int>(mShape.size())) {
        throw std::invalid_argument("Dimension out of bounds");
    }
    
    std::vector<size_t> newShape = mShape;
    newShape.erase(newShape.begin() + dim);
    
    Tensor result(newShape);
    result.fill(0.0f);
    
    if (newShape.empty()) {
        for (float val : mData) {
            result.mData[0] += val;
        }
        return result;
    }
    
    for (size_t i = 0; i < mData.size(); ++i) {
        auto indices = getMultiDimIndex(i);
        indices.erase(indices.begin() + dim);
        size_t resultIndex = result.getLinearIndex(indices);
        result.mData[resultIndex] += mData[i];
    }
    
    return result;
}

Tensor Tensor::mean(int dim) const {
    Tensor result = sum(dim);
    
    size_t divisor = (dim == -1) ? size() : mShape[dim];
    result.scalarMultiplyInPlace(1.0f / divisor);
    
    return result;
}

float Tensor::max() const {
    if (mData.empty()) {
        throw std::runtime_error("Cannot get max of empty tensor");
    }
    return *std::max_element(mData.begin(), mData.end());
}

float Tensor::min() const {
    if (mData.empty()) {
        throw std::runtime_error("Cannot get min of empty tensor");
    }
    return *std::min_element(mData.begin(), mData.end());
}

// =====================
// UTILITY FUNCTIONS
// =====================

Tensor Tensor::clone() const {
    Tensor result(mShape);
    std::copy(mData.begin(), mData.end(), result.mData.begin());
    return result;
}

} // namespace btd
