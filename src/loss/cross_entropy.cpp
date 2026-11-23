#include "loss/cross_entropy.hpp"

#include <cmath>
#include <stdexcept>

namespace btd {

namespace {

constexpr float kEpsilon = 1e-7f;

// For 1-D tensors each element is a sample; for batched data the first
// dimension is the batch size and the remaining ones are the classes.
size_t batchSize(const Tensor& predictions) {
    if (predictions.ndim() > 1) {
        return predictions.shape().front();
    }
    return predictions.size();
}

} // namespace

CrossEntropyLoss::CrossEntropyLoss()
    : last_input_({1}), last_output_({1}), last_target_({1}) {
    last_input_.fill(0.0f);
    last_output_.fill(0.0f);
    last_target_.fill(0.0f);
}

Tensor CrossEntropyLoss::forward(const Tensor& predictions, const Tensor& targets) {
    if (predictions.size() == 0 || targets.size() == 0) {
        throw std::invalid_argument("CrossEntropyLoss: tensors must not be empty");
    }
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument("CrossEntropyLoss: predictions and targets must have the same shape");
    }

    const float* pred = predictions.data();
    const float* target = targets.data();

    double loss = 0.0;
    for (size_t i = 0; i < predictions.size(); ++i) {
        loss -= static_cast<double>(target[i]) *
                std::log(static_cast<double>(pred[i]) + static_cast<double>(kEpsilon));
    }
    loss /= static_cast<double>(batchSize(predictions));

    last_input_ = predictions;
    last_target_ = targets;

    Tensor result({1});
    result.fill(static_cast<float>(loss));
    last_output_ = result;
    return result;
}

Tensor CrossEntropyLoss::backward(const Tensor& gradOutput) {
    if (gradOutput.size() == 0) {
        throw std::invalid_argument("CrossEntropyLoss: gradOutput must not be empty");
    }
    if (gradOutput.shape() != last_input_.shape() && gradOutput.size() != 1) {
        throw std::invalid_argument("CrossEntropyLoss: gradOutput must have the same shape as the predictions or be a scalar");
    }

    const float* pred = last_input_.data();
    const float* target = last_target_.data();
    const float* upstream = gradOutput.data();
    const double scale = 1.0 / static_cast<double>(batchSize(last_input_));
    const bool broadcast = gradOutput.size() == 1 && last_input_.size() != 1;

    Tensor grad(last_input_.shape());
    float* out = grad.data();
    for (size_t i = 0; i < grad.size(); ++i) {
        const double chain = broadcast ? static_cast<double>(upstream[0])
                                       : static_cast<double>(upstream[i]);
        out[i] = static_cast<float>(static_cast<double>(pred[i] - target[i]) * scale * chain);
    }
    return grad;
}

Tensor CrossEntropyLoss::backward(float gradOutput) {
    Tensor upstream({1});
    upstream.data()[0] = gradOutput;
    return backward(upstream);
}

const Tensor& CrossEntropyLoss::getLastInput() const {
    return last_input_;
}

const Tensor& CrossEntropyLoss::getLastOutput() const {
    return last_output_;
}

void CrossEntropyLoss::setLastInput(const Tensor& input) {
    last_input_ = input;
}

void CrossEntropyLoss::setLastOutput(const Tensor& output) {
    last_output_ = output;
}

const Tensor& CrossEntropyLoss::getLastTarget() const {
    return last_target_;
}

void CrossEntropyLoss::setLastTarget(const Tensor& target) {
    last_target_ = target;
}

} // namespace btd
