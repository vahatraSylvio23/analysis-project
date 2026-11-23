#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "loss/cross_entropy.hpp"

namespace {

btd::Tensor makeTensor(const std::vector<float>& values) {
    btd::Tensor tensor({values.size()});
    std::copy(values.begin(), values.end(), tensor.data());
    return tensor;
}

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    try {
        btd::CrossEntropyLoss loss;

        // Test 1: forward with a perfect prediction
        const btd::Tensor perfectPred = makeTensor({1.0f, 0.0f, 0.0f});
        const btd::Tensor target = makeTensor({1.0f, 0.0f, 0.0f});
        const btd::Tensor perfectLoss = loss.forward(perfectPred, target);
        check(perfectLoss.shape() == std::vector<size_t>{1}, "loss must be a scalar tensor");
        check(std::abs(perfectLoss.data()[0]) < 1e-6f, "perfect prediction should give ~0 loss");
        std::cout << "Perfect prediction loss: " << perfectLoss.data()[0] << std::endl;

        // Test 2: forward with a bad prediction
        const btd::Tensor badPred = makeTensor({0.33f, 0.33f, 0.34f});
        const btd::Tensor badLoss = loss.forward(badPred, target);
        const float expected = static_cast<float>(-std::log(0.33 + 1e-7) / 3.0);
        check(badLoss.data()[0] > 0.0f, "bad prediction should give a positive loss");
        check(std::abs(badLoss.data()[0] - expected) < 1e-5f, "bad prediction loss value is wrong");
        std::cout << "Bad prediction loss: " << badLoss.data()[0] << std::endl;

        // Test 3: backward returns the same shape as the predictions
        const btd::Tensor gradOutput = makeTensor({1.0f, 1.0f, 1.0f});
        const btd::Tensor grad = loss.backward(gradOutput);
        check(grad.shape() == badPred.shape(), "gradient shape must match predictions shape");
        std::cout << "Gradient shape matches predictions" << std::endl;

        // Test 4: backward produces a non-zero gradient
        check(grad.max() > 0.0f || grad.min() < 0.0f, "gradient must be non-zero");
        std::cout << "Gradient range: [" << grad.min() << ", " << grad.max() << "]" << std::endl;

        std::cout << "[PASS] test_loss" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_loss: " << e.what() << std::endl;
        return 1;
    }
}
