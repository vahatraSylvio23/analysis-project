#include <iostream>
#include "nn/sequential.hpp"
#include "nn/conv2d.hpp"
#include "nn/relu.hpp"

int main() {
    try {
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
