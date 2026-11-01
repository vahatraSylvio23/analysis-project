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
    
private:
    std::vector<size_t> mShape;
    std::vector<float> mData;
    
    /**
     * @brief Calculate the total number of elements from shape
     * @return Total number of elements
     */
    size_t calculateSize() const;
};

} // namespace btd

#endif // BTD_TENSOR_HPP
