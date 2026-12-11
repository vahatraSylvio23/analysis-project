#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include "nn/conv2d.hpp"

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkClose(float actual, float expected, const std::string& message) {
    check(std::fabs(actual - expected) < 1e-5f, message);
}

} // namespace

int main() {
    try {
        {
            btd::Conv2D conv(1, 1, 1);
            conv.getKernels().data()[0] = 2.0f;
            conv.getBias().data()[0] = 1.0f;

            btd::Tensor input({1, 1, 2, 2});
            const float values[] = {1.0f, 2.0f, 3.0f, 4.0f};
            std::copy(std::begin(values), std::end(values), input.data());
            const btd::Tensor output = conv.forward(input);
            check(output.shape() == std::vector<size_t>{1, 1, 2, 2},
                  "1x1 convolution output shape is incorrect");
            const float expectedOutput[] = {3.0f, 5.0f, 7.0f, 9.0f};
            for (size_t i = 0; i < output.size(); ++i) {
                checkClose(output.data()[i], expectedOutput[i],
                           "1x1 convolution output value is incorrect");
            }

            btd::Tensor outputGradient({1, 1, 2, 2});
            const float gradientValues[] = {1.0f, 2.0f, 3.0f, 4.0f};
            std::copy(std::begin(gradientValues), std::end(gradientValues),
                      outputGradient.data());
            const btd::Tensor inputGradient = conv.backward(outputGradient);
            const float expectedInputGradient[] = {2.0f, 4.0f, 6.0f, 8.0f};
            for (size_t i = 0; i < inputGradient.size(); ++i) {
                checkClose(inputGradient.data()[i], expectedInputGradient[i],
                           "Conv2D input gradient is incorrect");
            }

            const auto gradients = conv.getGradients();
            checkClose(gradients[0].data()[0], 30.0f,
                       "Conv2D kernel gradient is incorrect");
            checkClose(gradients[1].data()[0], 10.0f,
                       "Conv2D bias gradient is incorrect");
        }

        {
            btd::Conv2D conv(1, 1, 3, 1, 1);
            conv.getKernels().fill(1.0f);
            conv.getBias().fill(0.0f);
            btd::Tensor input({1, 1, 2, 2});
            input.fill(1.0f);
            const btd::Tensor output = conv.forward(input);
            check(output.shape() == std::vector<size_t>{1, 1, 2, 2},
                  "Padded convolution output shape is incorrect");
            for (size_t i = 0; i < output.size(); ++i) {
                checkClose(output.data()[i], 4.0f,
                           "Padded convolution output value is incorrect");
            }

            btd::Tensor outputGradient({1, 1, 2, 2});
            outputGradient.fill(1.0f);
            const btd::Tensor inputGradient = conv.backward(outputGradient);
            for (size_t i = 0; i < inputGradient.size(); ++i) {
                checkClose(inputGradient.data()[i], 4.0f,
                           "Padded convolution input gradient is incorrect");
            }
        }

        std::cout << "Conv2D forward, padding, and gradients verified: "
                  << " " << std::endl;

        std::cout << "[PASS] test_conv2d" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_conv2d: " << e.what() << std::endl;
        return 1;
    }
}
