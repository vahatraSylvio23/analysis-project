#include "loss/cross_entropy.hpp"

namespace btd {

float CrossEntropy::forward(const Tensor& /* predictions */, const Tensor& /* targets */) {
    // Placeholder implementation
    return 0.0f;
}

Tensor CrossEntropy::backward(const Tensor& predictions, const Tensor& /* targets */) {
    // Placeholder implementation
    return predictions;
}

} // namespace btd
