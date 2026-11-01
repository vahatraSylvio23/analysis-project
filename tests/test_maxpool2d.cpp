#include <iostream>
#include "nn/maxpool2d.hpp"

int main() {
    try {
        btd::MaxPool2D pool(2, 2);
        
        std::cout << "MaxPool2D layer created: " << pool.getName() << std::endl;
        
        std::cout << "[PASS] test_maxpool2d" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_maxpool2d: " << e.what() << std::endl;
        return 1;
    }
}
