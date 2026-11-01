#include <iostream>
#include "nn/relu.hpp"

int main() {
    try {
        btd::ReLU relu;
        
        std::cout << "ReLU layer created: " << relu.getName() << std::endl;
        
        std::cout << "[PASS] test_relu" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_relu: " << e.what() << std::endl;
        return 1;
    }
}
