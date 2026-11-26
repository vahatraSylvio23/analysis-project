#include <algorithm>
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

        // B7 - evaluate()

        // Empty dataset -> zero metrics
        {
            btd::Sequential model;
            btd::CrossEntropyLoss loss;
            btd::SGD optimizer(0.1f);
            btd::Trainer trainer(&model, &loss, &optimizer);
            const btd::TrainingMetrics m = trainer.evaluate({});
            check(m.loss == 0.0f && m.accuracy == 0.0f, "empty evaluate must give zeros");
            std::cout << "[OK] evaluate on empty dataset" << std::endl;
        }

        // Metrics are valid after training (accuracy, precision, recall, f1 in [0, 1], loss > 0)
        {
            btd::Sequential model;
            model.addLayer(std::make_shared<btd::Linear>(4, 3));
            model.addLayer(std::make_shared<btd::Softmax>());
            btd::CrossEntropyLoss loss;
            btd::SGD optimizer(0.5f);
            btd::Trainer trainer(&model, &loss, &optimizer);

            auto batches = makeToyBatches();
            for (int epoch = 0; epoch < 200; ++epoch) {
                trainer.trainEpoch(batches);
            }

            const btd::TrainingMetrics m = trainer.evaluate(batches);
            std::cout << "Metrics: loss=" << m.loss << " acc=" << m.accuracy
                      << " prec=" << m.precision << " rec=" << m.recall
                      << " f1=" << m.f1_score << std::endl;
            check(m.loss > 0.0f && std::isfinite(m.loss), "loss must be > 0 and finite");
            check(m.accuracy >= 0.0f && m.accuracy <= 1.0f, "accuracy must be in [0, 1]");
            check(m.precision >= 0.0f && m.precision <= 1.0f, "precision must be in [0, 1]");
            check(m.recall >= 0.0f && m.recall <= 1.0f, "recall must be in [0, 1]");
            check(m.f1_score >= 0.0f && m.f1_score <= 1.0f, "f1 must be in [0, 1]");
            check(m.accuracy > 0.99f, "a trained model must classify the toy data correctly");

            // evaluate() must not change the model (no backward, no optimizer step)
            const btd::TrainingMetrics again = trainer.evaluate(batches);
            check(again.loss == m.loss && again.accuracy == m.accuracy,
                  "evaluate must not modify the model");
            std::cout << "[OK] evaluate leaves the model unchanged" << std::endl;

            // Splitting the data into several unequal batches must not change the result
            const auto& inputs = batches[0].first;
            const auto& targets = batches[0].second;
            auto slice = [&](size_t from, size_t count) {
                btd::Tensor in({count, inputs.shape()[1]});
                btd::Tensor tg({count, targets.shape()[1]});
                std::copy(inputs.data() + from * inputs.shape()[1],
                          inputs.data() + (from + count) * inputs.shape()[1], in.data());
                std::copy(targets.data() + from * targets.shape()[1],
                          targets.data() + (from + count) * targets.shape()[1], tg.data());
                return std::make_pair(in, tg);
            };
            std::vector<std::pair<btd::Tensor, btd::Tensor>> split = {slice(0, 4), slice(4, 2)};
            const btd::TrainingMetrics s = trainer.evaluate(split);
            check(std::fabs(s.loss - m.loss) < 1e-5f, "loss must not depend on batching");
            check(std::fabs(s.accuracy - m.accuracy) < 1e-6f, "accuracy must not depend on batching");
            check(std::fabs(s.precision - m.precision) < 1e-6f, "precision must not depend on batching");
            check(std::fabs(s.recall - m.recall) < 1e-6f, "recall must not depend on batching");
            std::cout << "[OK] same metrics with batches of 4 + 2" << std::endl;
        }

        // B8 - Test 3: overfitting on a tiny dataset
        // 10 samples, 10 classes, 20 epochs -> accuracy must exceed 80%
        {
            btd::Dataset dataset(10, 10);
            auto rawBatches = dataset.getAllBatches(10);

            std::vector<std::pair<btd::Tensor, btd::Tensor>> batches;
            for (const auto& [images, labels] : rawBatches) {
                const size_t n = images.shape()[0];
                batches.emplace_back(images.reshape({n, images.size() / n}), labels);
            }

            btd::Sequential model;
            model.addLayer(std::make_shared<btd::Linear>(32 * 32 * 3, 10));
            model.addLayer(std::make_shared<btd::Softmax>());
            btd::CrossEntropyLoss loss;
            btd::SGD optimizer(0.01f);
            btd::Trainer trainer(&model, &loss, &optimizer);

            float firstLoss = 0.0f;
            float lastLoss = 0.0f;
            for (int epoch = 0; epoch < 20; ++epoch) {
                lastLoss = trainer.trainEpoch(batches);
                if (epoch == 0) {
                    firstLoss = lastLoss;
                }
            }

            const btd::TrainingMetrics m = trainer.evaluate(batches);
            std::cout << "Overfit (10 samples, 20 epochs): loss " << firstLoss << " -> "
                      << lastLoss << ", accuracy=" << m.accuracy << std::endl;
            check(lastLoss < firstLoss, "loss must decrease while overfitting");
            check(m.accuracy > 0.8f, "accuracy must be > 80% after 20 epochs on 10 samples");
        }

        std::cout << "[PASS] test_trainer" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_trainer: " << e.what() << std::endl;
        return 1;
    }
}
