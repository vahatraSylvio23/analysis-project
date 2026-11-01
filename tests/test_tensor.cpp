#include <iostream>
#include "tensor/tensor.hpp"

int main() {
    try {
        btd::Tensor t({2, 3, 4});
        
        std::cout << "Tensor created with shape: ";
        for (size_t s : t.shape()) {
            std::cout << s << " ";
        }
        std::cout << std::endl;
        
        std::cout << "Tensor size: " << t.size() << std::endl;
        std::cout << "Tensor ndim: " << t.ndim() << std::endl;
        
        std::cout << "[PASS] test_tensor" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_tensor: " << e.what() << std::endl;
        return 1;
    }
}
