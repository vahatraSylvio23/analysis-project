#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tensor/tensor.hpp"
#include "training/metrics.hpp"

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Build a [rows, cols] tensor from a flat list of values.
btd::Tensor makeTensor(size_t rows, size_t cols, const std::vector<float>& values) {
    btd::Tensor tensor({rows, cols});
    std::copy(values.begin(), values.end(), tensor.data());
    return tensor;
}

} // namespace

int main() {
    try {
        // B3 - Accuracy

        // All correct: [1,0,0] vs [1,0,0] -> 1.0
        {
            const auto pred = makeTensor(1, 3, {1.0f, 0.0f, 0.0f});
            const auto target = makeTensor(1, 3, {1.0f, 0.0f, 0.0f});
            const float acc = btd::computeAccuracy(pred, target);
            std::cout << "All correct: " << acc << std::endl;
            check(std::fabs(acc - 1.0f) < 1e-6f, "all correct must give 1.0");
        }

        // All wrong: [0,1,0] vs [1,0,0] -> 0.0
        {
            const auto pred = makeTensor(1, 3, {0.0f, 1.0f, 0.0f});
            const auto target = makeTensor(1, 3, {1.0f, 0.0f, 0.0f});
            const float acc = btd::computeAccuracy(pred, target);
            std::cout << "All wrong: " << acc << std::endl;
            check(std::fabs(acc) < 1e-6f, "all wrong must give 0.0");
        }

        // Batch of 4 samples, 3 classes, 3 correct -> 0.75
        {
            const auto pred = makeTensor(4, 3, {
                0.8f, 0.1f, 0.1f,   // class 0 (correct)
                0.2f, 0.7f, 0.1f,   // class 1 (correct)
                0.1f, 0.2f, 0.7f,   // class 2 (correct)
                0.6f, 0.3f, 0.1f    // class 0 (wrong, target is 2)
            });
            const auto target = makeTensor(4, 3, {
                1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f,
                0.0f, 0.0f, 1.0f
            });
            const float acc = btd::computeAccuracy(pred, target);
            std::cout << "Batch of 4 (3 correct): " << acc << std::endl;
            check(std::fabs(acc - 0.75f) < 1e-6f, "3 correct out of 4 must give 0.75");
        }

        std::cout << "[PASS] test_metrics" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_metrics: " << e.what() << std::endl;
        return 1;
    }
}
