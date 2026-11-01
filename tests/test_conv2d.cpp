#include <iostream>
#include "nn/conv2d.hpp"

int main() {
    try {
        btd::Conv2D conv(3, 32, 3, 1);
        
        std::cout << "Conv2D layer created: " << conv.getName() << std::endl;
        
        std::cout << "[PASS] test_conv2d" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_conv2d: " << e.what() << std::endl;
        return 1;
    }
}
