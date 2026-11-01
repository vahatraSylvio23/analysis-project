#include "data/dataset.hpp"

namespace btd {

Dataset::Dataset(const std::string& dataDir) 
    : mDataDir(dataDir) {
}

void Dataset::load() {
    // Placeholder implementation
}

std::vector<Tensor> Dataset::getBatch(int /* batchSize */) {
    // Placeholder implementation
    return std::vector<Tensor>();
}

size_t Dataset::getSize() const {
    return mSamples.size();
}

void Dataset::split(float /* trainRatio */, float /* valRatio */) {
    // Placeholder implementation
}

} // namespace btd
