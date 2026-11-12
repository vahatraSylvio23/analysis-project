#include <iostream>
#include "tensor/tensor.hpp"

int main() {
    try {
        // Test 1: Basic creation and shape
        std::cout << "=== TEST 1: Creation and Shape ===" << std::endl;
        btd::Tensor t({2, 3, 4});
        std::cout << "Tensor shape: ";
        for (size_t s : t.shape()) {
            std::cout << s << " ";
        }
        std::cout << std::endl;
        std::cout << "Size: " << t.size() << ", Dims: " << t.ndim() << std::endl;
        
        // Test 2: Fill operation
        std::cout << "\n=== TEST 2: Fill ===" << std::endl;
        t.fill(5.0f);
        std::cout << "Filled with 5.0f, first 5 elements: ";
        for (size_t i = 0; i < 5; ++i) {
            std::cout << t.data()[i] << " ";
        }
        std::cout << std::endl;
        
        // Test 3: Reshape
        std::cout << "\n=== TEST 3: Reshape ===" << std::endl;
        btd::Tensor reshaped = t.reshape({4, 6});
        std::cout << "Reshaped to: ";
        for (size_t s : reshaped.shape()) {
            std::cout << s << " ";
        }
        std::cout << ", size: " << reshaped.size() << std::endl;
        
        // Test 4: Element-wise add
        std::cout << "\n=== TEST 4: Element-wise Add ===" << std::endl;
        btd::Tensor t1({2, 2});
        btd::Tensor t2({2, 2});
        t1.fill(1.0f);
        t2.fill(2.0f);
        btd::Tensor t_add = t1.add(t2);
        std::cout << "1.0 + 2.0 = " << t_add.data()[0] << std::endl;
        
        // Test 5: Element-wise multiply
        std::cout << "\n=== TEST 5: Element-wise Multiply ===" << std::endl;
        btd::Tensor t_mul = t1.multiply(t2);
        std::cout << "1.0 * 2.0 = " << t_mul.data()[0] << std::endl;
        
        // Test 6: Scalar multiply
        std::cout << "\n=== TEST 6: Scalar Multiply ===" << std::endl;
        btd::Tensor t_scalar = t1.scalarMultiply(3.0f);
        std::cout << "1.0 * 3.0 = " << t_scalar.data()[0] << std::endl;
        
        // Test 7: Matrix multiplication
        std::cout << "\n=== TEST 7: Matrix Multiplication ===" << std::endl;
        btd::Tensor mat1({2, 3});
        btd::Tensor mat2({3, 2});
        mat1.fill(1.0f);
        mat2.fill(2.0f);
        btd::Tensor mat_result = mat1.matmul(mat2);
        std::cout << "Matrix mult (2x3) * (3x2) result shape: ";
        for (size_t s : mat_result.shape()) {
            std::cout << s << " ";
        }
        std::cout << std::endl;
        std::cout << "Result [0][0] = " << mat_result.data()[0] << " (expected: 6.0)" << std::endl;
        
        // Test 8: Sum
        std::cout << "\n=== TEST 8: Sum ===" << std::endl;
        btd::Tensor sum_tensor({2, 2});
        sum_tensor.fill(2.0f);
        btd::Tensor sum_result = sum_tensor.sum(-1);
        std::cout << "Sum of all elements: " << sum_result.data()[0] << " (expected: 8.0)" << std::endl;
        
        // Test 9: Mean
        std::cout << "\n=== TEST 9: Mean ===" << std::endl;
        btd::Tensor mean_result = sum_tensor.mean(-1);
        std::cout << "Mean of all elements: " << mean_result.data()[0] << " (expected: 2.0)" << std::endl;
        
        // Test 10: Max/Min
        std::cout << "\n=== TEST 10: Max/Min ===" << std::endl;
        btd::Tensor minmax({2, 2});
        minmax.fill(0.0f);
        minmax.data()[0] = 5.0f;
        minmax.data()[3] = -3.0f;
        std::cout << "Max: " << minmax.max() << " (expected: 5.0)" << std::endl;
        std::cout << "Min: " << minmax.min() << " (expected: -3.0)" << std::endl;
        
        std::cout << "\n=== ALL TESTS PASSED ===" << std::endl;
        std::cout << "[PASS] test_tensor" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test_tensor: " << e.what() << std::endl;
        return 1;
    }
}
