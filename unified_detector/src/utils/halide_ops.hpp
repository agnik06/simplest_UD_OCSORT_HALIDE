/**
 * @file   halide_ops.hpp
 * @brief  Halide replacements for the OpenCV operations used by the
 *         non-NEON detector preprocessing path.
 *
 * Each function here is a 1:1 stand-in for ONE OpenCV call. The custom
 * preprocessing ALGORITHM (nv_convert_resize_rotate, get_bgr_pixel_yuv/yvu,
 * the normalize_image control flow) is NOT touched -- only the OpenCV
 * operations and the cv::Mat container are replaced.
 *
 * Buffers are Halide::Runtime::Buffer, allocated INTERLEAVED (channel
 * innermost) so the memory layout is identical to cv::Mat CV_8UC3 / CV_32FC3
 * and can be handed straight to SNAP as NHWC.
 *
 * When USE_HALIDE_PREPROCESS is defined the AOT-compiled Halide pipelines are
 * used; otherwise every function falls back to the original OpenCV operation,
 * so this translation unit always compiles (even before the Linux-side AOT
 * artifacts under third_party/halide/ have been generated).
 */
#ifndef __HALIDE_OPS__
#define __HALIDE_OPS__

#include "HalideBuffer.h"

namespace halide_ops {

// NOTE: there is no resize op here on purpose -- cv::resize stays on OpenCV so
// the RGBA/BGR path remains bit-exact (a Halide bilinear would not be).

/**
 * @brief Rotate an interleaved 3-channel uint8 (BGR) image.
 *        Replaces cv::rotate, matching image_utils.cpp::rotate_image:
 *        clockwise_angle 90/180/270 -> CCW / 180 / CW. Any other angle
 *        returns the source unchanged.
 * @return a NEW buffer (width/height swapped for 90 and 270).
 */
Halide::Runtime::Buffer<uint8_t> rotate_bgr(
        Halide::Runtime::Buffer<uint8_t>& src, int clockwise_angle);

/**
 * @brief RGBA (interleaved 4-ch) -> BGR (interleaved 3-ch).
 *        Replaces cv::cvtColor(src, dst, CV_RGBA2BGR).
 * @param[in]  src interleaved 4-ch uint8 (R,G,B,A).
 * @param[out] dst interleaved 3-ch uint8 (B,G,R), MUST be pre-allocated to
 *             the same width/height as src.
 */
void rgba_to_bgr(Halide::Runtime::Buffer<uint8_t>& src,
                 Halide::Runtime::Buffer<uint8_t>& dst);

/**
 * @brief (uint8 - mean[c]) / scale[c] -> float32, interleaved 3-channel.
 *        Replaces the 3-channel branch of normalize_image
 *        (convertTo + subtract + divide).
 * @param[in]  src    interleaved 3-ch uint8.
 * @param[in]  means  per-channel means  (B,G,R order, length 3).
 * @param[in]  scales per-channel scales (B,G,R order, length 3).
 * @param[out] dst    interleaved 3-ch float32, MUST be pre-allocated to the
 *             same width/height as src.
 */
void normalize_bgr(Halide::Runtime::Buffer<uint8_t>& src,
                   const float means[3], const float scales[3],
                   Halide::Runtime::Buffer<float>& dst);

}  // namespace halide_ops

#endif  // __HALIDE_OPS__
