#include <iostream>
#include <stdexcept>
#include <string>
#include "data/dataset.hpp"
#include "nn/sequential.hpp"
#include "nn/conv2d.hpp"
#include "nn/relu.hpp"

int main() {
    try {
        btd::Dataset dataset(1, 2);
        const auto batch = dataset.getBatch(std::vector<int>{0});
        if (batch.first.shape() != std::vector<size_t>{1, 3, 32, 32}) {
            throw std::runtime_error("Dataset batches must use NCHW image layout");
        }
        const btd::Tensor& sourceImage = dataset.getImages().front();
        for (size_t y = 0; y < 32; ++y) {
            for (size_t x = 0; x < 32; ++x) {
                for (size_t channel = 0; channel < 3; ++channel) {
                    const size_t sourceIndex = (y * 32 + x) * 3 + channel;
                    const size_t batchIndex = channel * 32 * 32 + y * 32 + x;
                    if (batch.first.data()[batchIndex] != sourceImage.data()[sourceIndex]) {
                        throw std::runtime_error("Dataset NCHW conversion changed image values");
                    }
                }
            }
        }

        btd::Dataset splitDataset(16, 4);
        auto split = splitDataset.splitInto(0.85f, 0.15f);
        if (std::get<0>(split).getSize() + std::get<1>(split).getSize() !=
            splitDataset.getSize()) {
            throw std::runtime_error("Train/validation split must use all source samples");
        }
        if (std::get<2>(split).getSize() != 0) {
            throw std::runtime_error("A 100% train/validation split must leave no remainder");
        }

        btd::Sequential model;
        
        model.addLayer(std::make_shared<btd::Conv2D>(3, 32, 3, 1));
        model.addLayer(std::make_shared<btd::ReLU>());
        
        std::cout << "Sequential model created with " << model.getNumLayers() << " layers" << std::endl;
        
        std::cout << "[PASS] test_training" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_training: " << e.what() << std::endl;
        return 1;
    }
}
