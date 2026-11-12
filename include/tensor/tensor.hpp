#ifndef BTD_TENSOR_HPP
#define BTD_TENSOR_HPP

#include <vector>
#include <cstddef>
#include <memory>

namespace btd {

/**
 * @brief A multi-dimensional tensor class for storing numerical data
 */
class Tensor {
public:
    /**
     * @brief Constructor
     * @param shape The shape of the tensor
     */
    explicit Tensor(const std::vector<size_t>& shape);
    
    /**
     * @brief Get the shape of the tensor
     * @return The shape vector
     */
    const std::vector<size_t>& shape() const;
    
    /**
     * @brief Get the total number of elements
     * @return The number of elements
     */
    size_t size() const;
    
    /**
     * @brief Get the number of dimensions
     * @return The number of dimensions
     */
    size_t ndim() const;
    
    /**
     * @brief Access data pointer
     * @return Pointer to the underlying data
     */
    float* data();
    const float* data() const;
    
    // =====================
    // BASIC OPERATIONS
    // =====================
    
    /**
     * @brief Fill tensor with a constant value
     * @param value The value to fill with
     */
    void fill(float value);
    
    /**
     * @brief Fill tensor with random values (uniform distribution [-1, 1])
     */
    void fillRandom();
    
    /**
     * @brief Reshape the tensor to a new shape
     * @param newShape The new shape
     * @return Reshaped tensor
     */
    Tensor reshape(const std::vector<size_t>& newShape) const;
    
    /**
     * @brief Transpose two dimensions
     * @param dim0 First dimension index
     * @param dim1 Second dimension index
     * @return Transposed tensor
     */
    Tensor transpose(size_t dim0, size_t dim1) const;
    
    // =====================
    // ELEMENT-WISE OPERATIONS
    // =====================
    
    /**
     * @brief Element-wise addition
     * @param other The other tensor
     * @return Result tensor
     */
    Tensor add(const Tensor& other) const;
    
    /**
     * @brief Element-wise subtraction
     * @param other The other tensor
     * @return Result tensor
     */
    Tensor subtract(const Tensor& other) const;
    
    /**
     * @brief Element-wise multiplication
     * @param other The other tensor
     * @return Result tensor
     */
    Tensor multiply(const Tensor& other) const;
    
    /**
     * @brief Scalar multiplication
     * @param scalar The scalar value
     * @return Result tensor
     */
    Tensor scalarMultiply(float scalar) const;
    
    /**
     * @brief In-place element-wise addition
     * @param other The other tensor
     */
    void addInPlace(const Tensor& other);
    
    /**
     * @brief In-place scalar multiplication
     * @param scalar The scalar value
     */
    void scalarMultiplyInPlace(float scalar);
    
    // =====================
    // MATRIX OPERATIONS
    // =====================
    
    /**
     * @brief Matrix multiplication (for 2D tensors)
     * @param other The other tensor
     * @return Result tensor
     */
    Tensor matmul(const Tensor& other) const;
    
    // =====================
    // REDUCTION OPERATIONS
    // =====================
    
    /**
     * @brief Sum along a dimension
     * @param dim The dimension to sum along (-1 for all)
     * @return Result tensor with reduced dimension
     */
    Tensor sum(int dim = -1) const;
    
    /**
     * @brief Mean along a dimension
     * @param dim The dimension to compute mean along (-1 for all)
     * @return Result tensor with reduced dimension
     */
    Tensor mean(int dim = -1) const;
    
    /**
     * @brief Maximum value in tensor
     * @return The maximum value
     */
    float max() const;
    
    /**
     * @brief Minimum value in tensor
     * @return The minimum value
     */
    float min() const;
    
    // =====================
    // UTILITY FUNCTIONS
    // =====================
    
    /**
     * @brief Clone this tensor
     * @return A copy of this tensor
     */
    Tensor clone() const;
    
    /**
     * @brief Check if shapes are compatible for element-wise operations
     * @param other The other tensor
     * @return True if compatible
     */
    bool isShapeCompatible(const Tensor& other) const;
    
private:
    std::vector<size_t> mShape;
    std::vector<float> mData;
    
    /**
     * @brief Calculate the total number of elements from shape
     * @return Total number of elements
     */
    size_t calculateSize() const;
    
    /**
     * @brief Convert multi-dimensional indices to linear index
     * @param indices Multi-dimensional indices
     * @return Linear index
     */
    size_t getLinearIndex(const std::vector<size_t>& indices) const;
    
    /**
     * @brief Convert linear index to multi-dimensional indices
     * @param linearIndex Linear index
     * @return Multi-dimensional indices
     */
    std::vector<size_t> getMultiDimIndex(size_t linearIndex) const;
};

} // namespace btd

#endif // BTD_TENSOR_HPP
