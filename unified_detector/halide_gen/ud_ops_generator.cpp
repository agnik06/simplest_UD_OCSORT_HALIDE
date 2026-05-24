// ud_ops_generator.cpp
// =============================================================================
// Halide Generator for the detector preprocessing normalize step.
//
// SCOPE / DESIGN NOTE
// -------------------
// MINIMAL Halide inclusion. The hand-written preprocessing ALGORITHM is NOT
// touched -- the NEON intrinsics (for NV21/NV12), cv::cvtColor + cv::resize +
// cv::rotate (for RGBA/BGR), and the custom YUV loops all run unchanged from
// the OR baseline. Only ONE op is ported to Halide:
//
//     convertTo + subtract + divide    -> ud_normalize  (normalize_image)
//
// Provably bit-exact with the original normalize_image (3-channel branch):
//   - uint8 -> float32 cast: exact (all 256 uint8 values representable).
//   - subtract a mean in [0,255]: exact for any value in the resulting range.
//   - divide by scale = 1.0: identity in IEEE.
// No `strict_float()` needed -- no FMA or reassociation can change the result.
//
// cv::resize, cv::cvtColor, cv::rotate, NEON intrinsics, and custom loops are
// deliberately NOT ported. They either cannot be matched bit-exactly by Halide
// (cv::resize fixed-point bilinear) or they would mean modifying the team's
// hand-tuned algorithms.
//
// This file is HOST-SIDE ONLY. Compiled on Linux/WSL into a generator plugin;
// `gengen` then emits a cross-compiled static library + header for arm64-v8a.
//
// Buffer layout is INTERLEAVED (channel innermost), matching cv::Mat CV_8UC3
// / CV_32FC3:
//     dim(0) = x  (stride = channels)
//     dim(1) = y  (stride = channels * width)
//     dim(2) = c  (stride = 1)
// =============================================================================

#include "Halide.h"
using namespace Halide;

namespace {

// -----------------------------------------------------------------------------
// ud_normalize : (uint8 - mean) / scale -> float32
// -----------------------------------------------------------------------------
// Replaces the 3-channel branch of normalize_image:
//     uchar_image.convertTo(image, CV_32FC3);
//     image = image - cv_means;
//     cv::divide(image, cv_scales, image);
// Bit-exact with that path (per-element, no FMA contraction risk since each
// element is one subtract then one divide).
class UDNormalize : public Generator<UDNormalize> {
public:
    Input<Buffer<uint8_t>>  in{"in", 3};         // [x, y, c]  c = 3
    Input<Buffer<float>>    means{"means", 1};   // extent 3
    Input<Buffer<float>>    scales{"scales", 1}; // extent 3
    Output<Buffer<float>>   out{"out", 3};       // [x, y, c]  c = 3

    void generate() {
        Var x("x"), y("y"), c("c");

        out(x, y, c) = (cast<float>(in(x, y, c)) - means(c)) / scales(c);

        in.dim(0).set_stride(3);
        in.dim(2).set_stride(1).set_bounds(0, 3);
        means.dim(0).set_bounds(0, 3);
        scales.dim(0).set_bounds(0, 3);
        out.dim(0).set_stride(3);
        out.dim(2).set_stride(1).set_bounds(0, 3);

        out.reorder(c, x, y).unroll(c).vectorize(x, 8).parallel(y);
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(UDNormalize, ud_normalize)
