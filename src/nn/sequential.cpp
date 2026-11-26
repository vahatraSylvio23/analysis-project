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

std::vector<Tensor*> Sequential::getParameters() {
    std::vector<Tensor*> params;
    for (auto& layer : mLayers) {
        for (Tensor* p : layer->getParameters()) {
            params.push_back(p);
        }
    }
    return params;
}

std::vector<Tensor> Sequential::getGradients() const {
    std::vector<Tensor> grads;
    for (const auto& layer : mLayers) {
        for (const Tensor& g : layer->getGradients()) {
            grads.push_back(g);
        }
    }
    return grads;
}

size_t Sequential::getNumLayers() const {
    return mLayers.size();
}

} // namespace btd
