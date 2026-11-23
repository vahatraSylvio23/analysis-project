#include "optim/sgd.hpp"

#include <stdexcept>

namespace btd {

SGD::SGD(float learning_rate, float momentum)
    : mLearningRate(learning_rate), mMomentum(momentum) {
}

void SGD::step(std::vector<Tensor*> params, std::vector<Tensor> grads) {
    if (params.size() != grads.size()) {
        throw std::invalid_argument("SGD: params and grads must have the same size");
    }
    if (params.empty()) {
        return;
    }

    for (size_t i = 0; i < params.size(); ++i) {
        if (params[i] == nullptr) {
            throw std::invalid_argument("SGD: params must not contain null pointers");
        }
        *params[i] = params[i]->subtract(grads[i].scalarMultiply(mLearningRate));
    }
}

void SGD::step(Tensor& parameters, const Tensor& gradients) {
    step(std::vector<Tensor*>{&parameters}, std::vector<Tensor>{gradients});
}

void SGD::setLearningRate(float lr) {
    mLearningRate = lr;
}

float SGD::getLearningRate() const {
    return mLearningRate;
}

} // namespace btd
