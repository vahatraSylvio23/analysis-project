#include "tensor/tensor.hpp"
#include <stdexcept>
#include <numeric>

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

} // namespace btd
