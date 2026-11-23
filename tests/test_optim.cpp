#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "optim/sgd.hpp"

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

btd::Tensor scalar(float value) {
    btd::Tensor tensor({1});
    tensor.data()[0] = value;
    return tensor;
}

} // namespace

int main() {
    try {
        btd::SGD sgd(0.01f);

        // Test 1: update of a single parameter
        btd::Tensor w = scalar(1.0f);
        const btd::Tensor grad = scalar(0.1f);
        sgd.step({&w}, {grad});
        check(std::abs(w.data()[0] - 0.999f) < 1e-6f, "single parameter update is wrong");
        std::cout << "Single parameter: w = " << w.data()[0] << " (expected 0.999)" << std::endl;

        // Test 2: update of several parameters
        btd::Tensor w1 = scalar(1.0f);
        btd::Tensor w2 = scalar(2.0f);
        const btd::Tensor g1 = scalar(0.1f);
        const btd::Tensor g2 = scalar(0.2f);
        sgd.step({&w1, &w2}, {g1, g2});
        check(std::abs(w1.data()[0] - 0.999f) < 1e-6f, "first parameter update is wrong");
        check(std::abs(w2.data()[0] - 1.998f) < 1e-6f, "second parameter update is wrong");
        std::cout << "Multiple parameters: w1 = " << w1.data()[0]
                  << ", w2 = " << w2.data()[0] << std::endl;

        // Test 3: gradient descent direction (positive grad decreases the weight)
        btd::Tensor descentW = scalar(1.0f);
        const btd::Tensor descentGrad = scalar(0.5f);
        sgd.step({&descentW}, {descentGrad});
        check(descentW.data()[0] < 1.0f, "weight must decrease with a positive gradient");
        check(std::abs(descentW.data()[0] - 0.995f) < 1e-6f, "descent step value is wrong");
        std::cout << "Descent direction: " << descentW.data()[0] << " < 1.0" << std::endl;

        std::cout << "[PASS] test_optim" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_optim: " << e.what() << std::endl;
        return 1;
    }
}
