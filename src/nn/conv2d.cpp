#include "nn/conv2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>

namespace btd {
namespace {

int requirePositive(int value, const char* name) {
    if (value <= 0) {
        throw std::invalid_argument(std::string("Conv2D ") + name + " must be positive");
    }
    return value;
}

int requireNonNegative(int value, const char* name) {
    if (value < 0) {
        throw std::invalid_argument(std::string("Conv2D ") + name + " must not be negative");
    }
    return value;
}

} // namespace

Conv2D::Conv2D(int inChannels, int outChannels, int kernelSize, int stride, int padding)
    : mInChannels(requirePositive(inChannels, "inChannels")),
      mOutChannels(requirePositive(outChannels, "outChannels")),
      mKernelSize(requirePositive(kernelSize, "kernelSize")),
      mStride(requirePositive(stride, "stride")),
      mPadding(requireNonNegative(padding, "padding")),
      mKernels({static_cast<size_t>(mOutChannels), static_cast<size_t>(mInChannels),
                static_cast<size_t>(mKernelSize), static_cast<size_t>(mKernelSize)}),
      mBias({static_cast<size_t>(mOutChannels)}),
      mKernelGrad({static_cast<size_t>(mOutChannels), static_cast<size_t>(mInChannels),
                   static_cast<size_t>(mKernelSize), static_cast<size_t>(mKernelSize)}),
      mBiasGrad({static_cast<size_t>(mOutChannels)}) {
    const float fanIn = static_cast<float>(mKernelSize) *
                        static_cast<float>(mKernelSize) *
                        static_cast<float>(mInChannels);
    const float stddev = std::sqrt(2.0f / fanIn);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> distribution(0.0f, stddev);

    for (size_t i = 0; i < mKernels.size(); ++i) {
        mKernels.data()[i] = distribution(gen);
    }

    mBias.fill(0.0f);
    mKernelGrad.fill(0.0f);
    mBiasGrad.fill(0.0f);
}

Tensor Conv2D::forward(const Tensor& input) {
    mLastInputShape.clear();
    mLastInput.clear();
    if (input.ndim() != 4) {
        throw std::invalid_argument(
            "Conv2D expects NCHW input (batch, channels, height, width)");
    }

    const size_t batch = input.shape()[0];
    const size_t inChannels = input.shape()[1];
    const size_t inHeight = input.shape()[2];
    const size_t inWidth = input.shape()[3];
    if (batch == 0 || inChannels != static_cast<size_t>(mInChannels) ||
        inHeight == 0 || inWidth == 0) {
        throw std::invalid_argument("Conv2D input dimensions do not match the layer");
    }

    const size_t paddedHeight = inHeight + 2 * static_cast<size_t>(mPadding);
    const size_t paddedWidth = inWidth + 2 * static_cast<size_t>(mPadding);
    if (paddedHeight < static_cast<size_t>(mKernelSize) ||
        paddedWidth < static_cast<size_t>(mKernelSize)) {
        throw std::invalid_argument("Conv2D kernel is larger than the padded input");
    }

    const size_t outHeight =
        (paddedHeight - static_cast<size_t>(mKernelSize)) / static_cast<size_t>(mStride) + 1;
    const size_t outWidth =
        (paddedWidth - static_cast<size_t>(mKernelSize)) / static_cast<size_t>(mStride) + 1;

    mLastInputShape = input.shape();
    mLastInput.assign(input.data(), input.data() + input.size());

    Tensor output({batch, static_cast<size_t>(mOutChannels), outHeight, outWidth});
    const float* inputData = input.data();
    const float* kernelData = mKernels.data();
    const float* biasData = mBias.data();
    float* outputData = output.data();

    for (size_t b = 0; b < batch; ++b) {
        for (size_t oc = 0; oc < static_cast<size_t>(mOutChannels); ++oc) {
            for (size_t oh = 0; oh < outHeight; ++oh) {
                for (size_t ow = 0; ow < outWidth; ++ow) {
                    float sum = biasData[oc];
                    for (size_t ic = 0; ic < inChannels; ++ic) {
                        for (int kh = 0; kh < mKernelSize; ++kh) {
                            const auto ih =
                                static_cast<std::ptrdiff_t>(oh * mStride + kh) - mPadding;
                            if (ih < 0 || ih >= static_cast<std::ptrdiff_t>(inHeight)) {
                                continue;
                            }
                            for (int kw = 0; kw < mKernelSize; ++kw) {
                                const auto iw =
                                    static_cast<std::ptrdiff_t>(ow * mStride + kw) - mPadding;
                                if (iw < 0 || iw >= static_cast<std::ptrdiff_t>(inWidth)) {
                                    continue;
                                }

                                const size_t inputIndex =
                                    ((b * inChannels + ic) * inHeight +
                                     static_cast<size_t>(ih)) * inWidth +
                                    static_cast<size_t>(iw);
                                const size_t kernelIndex =
                                    ((oc * inChannels + ic) * mKernelSize + kh) *
                                    mKernelSize + kw;
                                sum += inputData[inputIndex] * kernelData[kernelIndex];
                            }
                        }
                    }

                    const size_t outputIndex =
                        ((b * static_cast<size_t>(mOutChannels) + oc) * outHeight + oh) *
                        outWidth + ow;
                    outputData[outputIndex] = sum;
                }
            }
        }
    }

    return output;
}

Tensor Conv2D::backward(const Tensor& gradOutput) {
    if (mLastInputShape.empty()) {
        throw std::logic_error("Conv2D backward called before forward");
    }
    if (gradOutput.ndim() != 4) {
        throw std::invalid_argument("Conv2D backward expects a 4D gradient");
    }

    const size_t batch = mLastInputShape[0];
    const size_t inChannels = mLastInputShape[1];
    const size_t inHeight = mLastInputShape[2];
    const size_t inWidth = mLastInputShape[3];
    const size_t paddedHeight = inHeight + 2 * static_cast<size_t>(mPadding);
    const size_t paddedWidth = inWidth + 2 * static_cast<size_t>(mPadding);
    const size_t outHeight =
        (paddedHeight - static_cast<size_t>(mKernelSize)) / static_cast<size_t>(mStride) + 1;
    const size_t outWidth =
        (paddedWidth - static_cast<size_t>(mKernelSize)) / static_cast<size_t>(mStride) + 1;
    const std::vector<size_t> expectedShape{
        batch, static_cast<size_t>(mOutChannels), outHeight, outWidth};
    if (gradOutput.shape() != expectedShape) {
        throw std::invalid_argument("Conv2D backward gradient shape does not match forward output");
    }

    mKernelGrad.fill(0.0f);
    mBiasGrad.fill(0.0f);
    Tensor gradInput(mLastInputShape);
    gradInput.fill(0.0f);

    const float* inputData = mLastInput.data();
    const float* kernelData = mKernels.data();
    const float* gradOutputData = gradOutput.data();
    float* kernelGradData = mKernelGrad.data();
    float* biasGradData = mBiasGrad.data();
    float* gradInputData = gradInput.data();

    for (size_t b = 0; b < batch; ++b) {
        for (size_t oc = 0; oc < static_cast<size_t>(mOutChannels); ++oc) {
            for (size_t oh = 0; oh < outHeight; ++oh) {
                for (size_t ow = 0; ow < outWidth; ++ow) {
                    const size_t outputIndex =
                        ((b * static_cast<size_t>(mOutChannels) + oc) * outHeight + oh) *
                        outWidth + ow;
                    const float outputGradient = gradOutputData[outputIndex];
                    biasGradData[oc] += outputGradient;

                    for (size_t ic = 0; ic < inChannels; ++ic) {
                        for (int kh = 0; kh < mKernelSize; ++kh) {
                            const auto ih =
                                static_cast<std::ptrdiff_t>(oh * mStride + kh) - mPadding;
                            if (ih < 0 || ih >= static_cast<std::ptrdiff_t>(inHeight)) {
                                continue;
                            }
                            for (int kw = 0; kw < mKernelSize; ++kw) {
                                const auto iw =
                                    static_cast<std::ptrdiff_t>(ow * mStride + kw) - mPadding;
                                if (iw < 0 || iw >= static_cast<std::ptrdiff_t>(inWidth)) {
                                    continue;
                                }

                                const size_t inputIndex =
                                    ((b * inChannels + ic) * inHeight +
                                     static_cast<size_t>(ih)) * inWidth +
                                    static_cast<size_t>(iw);
                                const size_t kernelIndex =
                                    ((oc * inChannels + ic) * mKernelSize + kh) *
                                    mKernelSize + kw;

                                kernelGradData[kernelIndex] +=
                                    inputData[inputIndex] * outputGradient;
                                gradInputData[inputIndex] +=
                                    kernelData[kernelIndex] * outputGradient;
                            }
                        }
                    }
                }
            }
        }
    }

    return gradInput;
}

std::vector<Tensor*> Conv2D::getParameters() {
    return {&mKernels, &mBias};
}

std::vector<Tensor> Conv2D::getGradients() const {
    return {mKernelGrad, mBiasGrad};
}

std::string Conv2D::getName() const {
    return "Conv2D";
}

Tensor& Conv2D::getKernels() {
    return mKernels;
}

Tensor& Conv2D::getBias() {
    return mBias;
}

} // namespace btd
