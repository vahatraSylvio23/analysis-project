#include "nn/sequential.hpp"

namespace btd {

void Sequential::addLayer(std::shared_ptr<Layer> layer) {
    mLayers.push_back(layer);
}

Tensor Sequential::forward(const Tensor& input) {
    Tensor output = input;
    for (auto& layer : mLayers) {
        output = layer->forward(output);
    }
    return output;
}

Tensor Sequential::backward(const Tensor& gradOutput) {
    Tensor gradient = gradOutput;
    for (auto it = mLayers.rbegin(); it != mLayers.rend(); ++it) {
        gradient = (*it)->backward(gradient);
    }
    return gradient;
}

size_t Sequential::getNumLayers() const {
    return mLayers.size();
}

} // namespace btd
