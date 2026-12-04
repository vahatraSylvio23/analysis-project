#include <iostream>
#include <stdexcept>
#include <string>

#include "nn/flatten.hpp"

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    try {
        btd::Flatten flatten;
        btd::Tensor input({2, 2, 2, 2});
        for (size_t i = 0; i < input.size(); ++i) {
            input.data()[i] = static_cast<float>(i + 1);
        }

        const btd::Tensor output = flatten.forward(input);
        check(output.shape() == std::vector<size_t>{2, 8},
              "Flatten must keep the batch dimension");
        for (size_t i = 0; i < input.size(); ++i) {
            check(output.data()[i] == input.data()[i],
                  "Flatten must preserve the order of tensor values");
        }

        btd::Tensor outputGradient({2, 8});
        for (size_t i = 0; i < outputGradient.size(); ++i) {
            outputGradient.data()[i] = static_cast<float>(i + 1);
        }
        const btd::Tensor inputGradient = flatten.backward(outputGradient);
        check(inputGradient.shape() == input.shape(),
              "Flatten backward must restore the input shape");
        for (size_t i = 0; i < outputGradient.size(); ++i) {
            check(inputGradient.data()[i] == outputGradient.data()[i],
                  "Flatten backward must preserve gradient values");
        }

        std::cout << "[PASS] test_flatten" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_flatten: " << e.what() << std::endl;
        return 1;
    }
}
