#ifndef BTD_BRAIN_TUMOR_MODEL_HPP
#define BTD_BRAIN_TUMOR_MODEL_HPP

#include "nn/sequential.hpp"

namespace btd {

/**
 * @brief Build the project's fixed CNN architecture for the requested classes.
 */
Sequential buildBrainTumorModel(size_t numClasses);

} // namespace btd

#endif // BTD_BRAIN_TUMOR_MODEL_HPP
