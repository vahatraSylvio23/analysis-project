#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "loss/cross_entropy.hpp"
#include "optim/sgd.hpp"

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

btd::Tensor makeTensor(const std::vector<float>& values) {
    btd::Tensor tensor({values.size()});
    std::copy(values.begin(), values.end(), tensor.data());
    return tensor;
}

} // namespace

int main() {
    try {
        btd::CrossEntropyLoss criterion;
        btd::SGD optimizer(0.1f);

        // Create the tensors: one sample with three class probabilities.
        btd::Tensor predictions = makeTensor({0.33f, 0.33f, 0.34f});
        const btd::Tensor targets = makeTensor({1.0f, 0.0f, 0.0f});

        float previousLoss = criterion.forward(predictions, targets).data()[0];
        std::cout << "Initial loss: " << previousLoss << std::endl;

        // forward -> backward(1.0) -> optimizer.step()
        for (int step = 0; step < 3; ++step) {
            criterion.forward(predictions, targets);
            const btd::Tensor grad = criterion.backward(1.0f);

            std::vector<btd::Tensor*> params{&predictions};
            std::vector<btd::Tensor> grads{grad};
            optimizer.step(params, grads);

            const float currentLoss = criterion.forward(predictions, targets).data()[0];
            std::cout << "Loss after step " << (step + 1) << ": " << currentLoss << std::endl;
            check(currentLoss < previousLoss, "loss must decrease after an optimizer step");
            previousLoss = currentLoss;
        }

        std::cout << "[PASS] test_integration" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_integration: " << e.what() << std::endl;
        return 1;
    }
}
