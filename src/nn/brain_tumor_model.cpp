#include "nn/brain_tumor_model.hpp"

#include "nn/conv2d.hpp"
#include "nn/flatten.hpp"
#include "nn/linear.hpp"
#include "nn/maxpool2d.hpp"
#include "nn/relu.hpp"
#include "nn/softmax.hpp"

#include <memory>
#include <stdexcept>

namespace btd {

Sequential buildBrainTumorModel(size_t numClasses) {
    if (numClasses == 0) {
        throw std::invalid_argument("Brain tumor model requires at least one class");
    }

    Sequential model;
    model.addLayer(std::make_shared<Conv2D>(3, 32, 3, 1, 1));
    model.addLayer(std::make_shared<ReLU>());
    model.addLayer(std::make_shared<MaxPool2D>(2, 2));
    model.addLayer(std::make_shared<Conv2D>(32, 64, 3, 1, 1));
    model.addLayer(std::make_shared<ReLU>());
    model.addLayer(std::make_shared<MaxPool2D>(2, 2));
    model.addLayer(std::make_shared<Flatten>());
    model.addLayer(std::make_shared<Linear>(64 * 8 * 8, 128));
    model.addLayer(std::make_shared<ReLU>());
    model.addLayer(std::make_shared<Linear>(128, static_cast<int>(numClasses)));
    model.addLayer(std::make_shared<Softmax>());
    return model;
}

} // namespace btd
