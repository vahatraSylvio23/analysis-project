#include "optim/sgd.hpp"

namespace btd {

SGD::SGD(float learningRate, float momentum)
    : mLearningRate(learningRate), mMomentum(momentum) {
}

void SGD::step(Tensor& /* parameters */, const Tensor& /* gradients */) {
    // Placeholder implementation
}

void SGD::setLearningRate(float lr) {
    mLearningRate = lr;
}

float SGD::getLearningRate() const {
    return mLearningRate;
}

} // namespace btd
