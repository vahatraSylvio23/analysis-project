#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "data/dataset.hpp"
#include "nn/linear.hpp"
#include "nn/sequential.hpp"
#include "nn/softmax.hpp"
#include "optim/sgd.hpp"
#include "loss/cross_entropy.hpp"
#include "training/trainer.hpp"

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Small separable problem: 3 classes, 4 features, class k has a high value on feature k.
std::vector<std::pair<btd::Tensor, btd::Tensor>> makeToyBatches() {
    const size_t batch = 6;
    const size_t features = 4;
    const size_t classes = 3;

    btd::Tensor inputs({batch, features});
    btd::Tensor targets({batch, classes});
    inputs.fill(0.1f);
    targets.fill(0.0f);

    for (size_t i = 0; i < batch; ++i) {
        const size_t cls = i % classes;
        inputs.data()[i * features + cls] = 1.0f;
        targets.data()[i * classes + cls] = 1.0f;
    }
    return {{inputs, targets}};
}

} // namespace

int main() {
    try {
        // Test 1: empty dataset returns 0
        {
            btd::Sequential model;
            btd::CrossEntropyLoss loss;
            btd::SGD optimizer(0.1f);
            btd::Trainer trainer(&model, &loss, &optimizer);
            check(trainer.trainEpoch({}) == 0.0f, "empty dataset must give loss 0");
            std::cout << "[OK] empty dataset" << std::endl;
        }

        // Test 2: the loss decreases over epochs (the model really learns)
        {
            btd::Sequential model;
            model.addLayer(std::make_shared<btd::Linear>(4, 3));
            model.addLayer(std::make_shared<btd::Softmax>());
            btd::CrossEntropyLoss loss;
            btd::SGD optimizer(0.5f);
            btd::Trainer trainer(&model, &loss, &optimizer);

            auto batches = makeToyBatches();
            const float loss1 = trainer.trainEpoch(batches);
            const float loss2 = trainer.trainEpoch(batches);
            const float loss3 = trainer.trainEpoch(batches);
            std::cout << "Loss epochs: " << loss1 << " > " << loss2 << " > " << loss3 << std::endl;
            check(loss1 > loss2 && loss2 > loss3, "loss must decrease across epochs");
        }

        // Test 3: mock dataset (100 samples, 10 classes), 1 epoch -> valid loss
        {
            btd::Dataset dataset(100, 10);
            auto rawBatches = dataset.getAllBatches(32);

            // Flatten each batch to [batch, 3072] (done here because the Flatten
            // layer currently flattens the whole batch to 1D).
            std::vector<std::pair<btd::Tensor, btd::Tensor>> batches;
            for (const auto& [images, labels] : rawBatches) {
                const size_t n = images.shape()[0];
                batches.emplace_back(images.reshape({n, images.size() / n}), labels);
            }

            btd::Sequential model;
            model.addLayer(std::make_shared<btd::Linear>(32 * 32 * 3, 10));
            model.addLayer(std::make_shared<btd::Softmax>());
            btd::CrossEntropyLoss loss;
            btd::SGD optimizer(0.001f);
            btd::Trainer trainer(&model, &loss, &optimizer);

            const float epochLoss = trainer.trainEpoch(batches);
            std::cout << "Mock dataset loss: " << epochLoss << std::endl;
            check(std::isfinite(epochLoss), "loss must not be NaN/Inf");
            check(epochLoss > 0.0f, "loss must be positive");
        }

        std::cout << "[PASS] test_trainer" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_trainer: " << e.what() << std::endl;
        return 1;
    }
}
