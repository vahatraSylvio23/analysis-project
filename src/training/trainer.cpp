#include "training/trainer.hpp"

namespace btd {

Trainer::Trainer(Sequential* model, Dataset* dataset)
    : mModel(model), mDataset(dataset) {
}

void Trainer::train(int /* epochs */, int /* batchSize */) {
    // Placeholder implementation
}

void Trainer::evaluate(const Dataset& /* dataset */) {
    // Placeholder implementation
}

} // namespace btd
