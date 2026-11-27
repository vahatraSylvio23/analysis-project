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

// Build a [rows, classes] one-hot tensor from a list of class indices.
btd::Tensor makeOneHot(const std::vector<int>& classes, size_t numClasses) {
    btd::Tensor tensor({classes.size(), numClasses});
    tensor.fill(0.0f);
    for (size_t i = 0; i < classes.size(); ++i) {
        tensor.data()[i * numClasses + static_cast<size_t>(classes[i])] = 1.0f;
    }
    return tensor;
}

bool near(float a, float b) {
    return std::fabs(a - b) < 1e-4f;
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

        // B4 - Precision & Recall (macro average over classes)

        // Perfect predictions (all 3 classes present) -> precision = recall = 1
        {
            const auto target = makeOneHot({0, 1, 2, 0, 1, 2}, 3);
            const auto pred = makeOneHot({0, 1, 2, 0, 1, 2}, 3);
            const float p = btd::computePrecision(pred, target);
            const float r = btd::computeRecall(pred, target);
            std::cout << "Perfect: precision=" << p << " recall=" << r << std::endl;
            check(near(p, 1.0f) && near(r, 1.0f), "perfect predictions must give 1.0");
        }

        // Known case: targets [0,0,0,1,2], predictions [0,0,1,1,2]
        //   class 0: TP=2 FP=0 FN=1 -> P=1.0   R=0.6667
        //   class 1: TP=1 FP=1 FN=0 -> P=0.5   R=1.0
        //   class 2: TP=1 FP=0 FN=0 -> P=1.0   R=1.0
        //   macro precision = 0.8333, macro recall = 0.8889
        {
            const auto target = makeOneHot({0, 0, 0, 1, 2}, 3);
            const auto pred = makeOneHot({0, 0, 1, 1, 2}, 3);
            const float p = btd::computePrecision(pred, target);
            const float r = btd::computeRecall(pred, target);
            std::cout << "Known case: precision=" << p << " recall=" << r << std::endl;
            check(near(p, 0.8333f), "macro precision must be 0.8333");
            check(near(r, 0.8889f), "macro recall must be 0.8889");
        }

        // Everything wrong -> precision = recall = 0
        {
            const auto target = makeOneHot({0, 1, 2}, 3);
            const auto pred = makeOneHot({1, 2, 0}, 3);
            const float p = btd::computePrecision(pred, target);
            const float r = btd::computeRecall(pred, target);
            std::cout << "All wrong: precision=" << p << " recall=" << r << std::endl;
            check(near(p, 0.0f) && near(r, 0.0f), "all wrong must give 0.0");
        }

        // Both metrics stay in [0, 1] on soft (non one-hot) predictions
        {
            const auto target = makeOneHot({0, 1, 2, 1}, 3);
            const auto pred = makeTensor(4, 3, {
                0.5f, 0.3f, 0.2f,
                0.1f, 0.6f, 0.3f,
                0.4f, 0.4f, 0.2f,
                0.2f, 0.2f, 0.6f
            });
            const float p = btd::computePrecision(pred, target);
            const float r = btd::computeRecall(pred, target);
            std::cout << "Soft predictions: precision=" << p << " recall=" << r << std::endl;
            check(p >= 0.0f && p <= 1.0f, "precision must be in [0, 1]");
            check(r >= 0.0f && r <= 1.0f, "recall must be in [0, 1]");
        }

        // B5 - F1-score = 2 * (precision * recall) / (precision + recall)

        // Perfect predictions -> F1 = 1
        {
            const auto target = makeOneHot({0, 1, 2, 0, 1, 2}, 3);
            const auto pred = makeOneHot({0, 1, 2, 0, 1, 2}, 3);
            const float f1 = btd::computeF1Score(pred, target);
            std::cout << "Perfect: f1=" << f1 << std::endl;
            check(near(f1, 1.0f), "perfect predictions must give F1 = 1.0");
        }

        // Everything wrong -> F1 = 0 (no division by zero, no NaN)
        {
            const auto target = makeOneHot({0, 1, 2}, 3);
            const auto pred = makeOneHot({1, 2, 0}, 3);
            const float f1 = btd::computeF1Score(pred, target);
            std::cout << "All wrong: f1=" << f1 << std::endl;
            check(std::isfinite(f1) && near(f1, 0.0f), "all wrong must give F1 = 0.0");
        }

        // Known case (same as B4): P = 0.8333, R = 0.8889
        //   F1 = 2 * 0.8333 * 0.8889 / (0.8333 + 0.8889) = 0.8602
        {
            const auto target = makeOneHot({0, 0, 0, 1, 2}, 3);
            const auto pred = makeOneHot({0, 0, 1, 1, 2}, 3);
            const float p = btd::computePrecision(pred, target);
            const float r = btd::computeRecall(pred, target);
            const float f1 = btd::computeF1Score(pred, target);
            std::cout << "Known case: f1=" << f1 << std::endl;
            check(near(f1, 2.0f * p * r / (p + r)), "F1 must follow the formula");
            check(near(f1, 0.8602f), "F1 must be 0.8602");
        }

        // F1 stays in [0, 1] on soft predictions
        {
            const auto target = makeOneHot({0, 1, 2, 1}, 3);
            const auto pred = makeTensor(4, 3, {
                0.5f, 0.3f, 0.2f,
                0.1f, 0.6f, 0.3f,
                0.4f, 0.4f, 0.2f,
                0.2f, 0.2f, 0.6f
            });
            const float f1 = btd::computeF1Score(pred, target);
            std::cout << "Soft predictions: f1=" << f1 << std::endl;
            check(f1 >= 0.0f && f1 <= 1.0f, "F1 must be in [0, 1]");
        }

        // B6 - Confusion matrix: matrix[true_class][pred_class] = count

        // Known case: targets [0,0,0,1,2], predictions [0,0,1,1,2]
        //   row 0 (true 0): 2 predicted 0, 1 predicted 1
        //   row 1 (true 1): 1 predicted 1
        //   row 2 (true 2): 1 predicted 2
        {
            const auto target = makeOneHot({0, 0, 0, 1, 2}, 3);
            const auto pred = makeOneHot({0, 0, 1, 1, 2}, 3);
            const auto cm = btd::computeConfusionMatrix(pred, target);

            check(cm.size() == 3, "matrix must have num_classes rows");
            for (const auto& row : cm) {
                check(row.size() == 3, "matrix must have num_classes columns");
            }

            const std::vector<std::vector<int>> expected = {
                {2, 1, 0},
                {0, 1, 0},
                {0, 0, 1}
            };
            check(cm == expected, "confusion matrix content is wrong");
            std::cout << "Known case: confusion matrix OK (3x3)" << std::endl;
        }

        // Diagonal sum == number of correct samples, total sum == number of samples
        {
            const auto target = makeOneHot({0, 1, 2, 1, 0, 2, 1}, 3);
            const auto pred = makeOneHot({0, 1, 1, 1, 2, 2, 0}, 3);
            const auto cm = btd::computeConfusionMatrix(pred, target);

            int diagonal = 0;
            int total = 0;
            for (size_t i = 0; i < cm.size(); ++i) {
                for (size_t j = 0; j < cm[i].size(); ++j) {
                    total += cm[i][j];
                    if (i == j) {
                        diagonal += cm[i][j];
                    }
                }
            }
            const float acc = btd::computeAccuracy(pred, target);
            std::cout << "Diagonal=" << diagonal << " total=" << total
                      << " accuracy=" << acc << std::endl;

            check(total == 7, "sum of the matrix must be the number of samples");
            check(diagonal == 4, "diagonal must be the number of correct samples");
            check(near(acc, static_cast<float>(diagonal) / static_cast<float>(total)),
                  "diagonal / total must match accuracy");
        }

        // Perfect predictions -> only the diagonal is filled
        {
            const auto target = makeOneHot({0, 1, 2, 0, 1, 2}, 3);
            const auto cm = btd::computeConfusionMatrix(target, target);
            for (size_t i = 0; i < cm.size(); ++i) {
                for (size_t j = 0; j < cm[i].size(); ++j) {
                    check(cm[i][j] == (i == j ? 2 : 0), "perfect case must be diagonal");
                }
            }
            std::cout << "Perfect: only the diagonal is filled" << std::endl;
        }

        std::cout << "[PASS] test_metrics" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_metrics: " << e.what() << std::endl;
        return 1;
    }
}
