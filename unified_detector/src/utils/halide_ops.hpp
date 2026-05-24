/**
 * @file   halide_ops.hpp
 * @brief  Halide replacement for the normalize step of detector preprocessing.
 *
 * MINIMAL Halide inclusion: only the normalize op is here. cv::resize,
 * cv::cvtColor, cv::rotate, the NEON intrinsics, and all custom YUV loops
 * stay on OpenCV / hand-tuned code in image_utils.cpp -- byte-identical with
 * the OR baseline.
 *
 * When USE_HALIDE_PREPROCESS is defined the AOT-compiled Halide pipeline is
 * used; otherwise it falls back to OpenCV (so the file always compiles, even
 * before the Linux-side AOT artifact under third_party/halide/ is generated).
 */
#ifndef __HALIDE_OPS__
#define __HALIDE_OPS__

#include "HalideBuffer.h"

namespace halide_ops {

/**
 * @brief (uint8 - mean[c]) / scale[c] -> float32, interleaved 3-channel.
 *        Replaces the 3-channel branch of normalize_image
 *        (convertTo + subtract + divide). Bit-exact by IEEE arithmetic.
 *        Used by normalize_image_halide -- both src and dst are typically
 *        zero-copy Halide-buffer views over OpenCV-allocated cv::Mats, so
 *        SNAP receives OpenCV-allocator memory with Halide-written bytes.
 * @param[in]  src    interleaved 3-ch uint8 (zero-copy view).
 * @param[in]  means  per-channel means  (B,G,R order, length 3).
 * @param[in]  scales per-channel scales (B,G,R order, length 3).
 * @param[out] dst    interleaved 3-ch float32 (zero-copy view).
 */
void normalize_bgr(Halide::Runtime::Buffer<uint8_t>& src,
                   const float means[3], const float scales[3],
                   Halide::Runtime::Buffer<float>& dst);

}  // namespace halide_ops

#endif  // __HALIDE_OPS__
