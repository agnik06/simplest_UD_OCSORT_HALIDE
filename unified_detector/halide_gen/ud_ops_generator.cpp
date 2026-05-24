// ud_ops_generator.cpp
// =============================================================================
// Halide Generators for the detector NON-NEON preprocessing path.
//
// SCOPE / DESIGN NOTE
// -------------------
// Per the team direction, the hand-written preprocessing ALGORITHM is NOT
// rewritten. Each Generator below is a 1:1 replacement for ONE OpenCV
// operation that the non-NEON detector preprocess path used. Only operations
// that are PROVABLY BIT-EXACT with their OpenCV counterpart are moved to
// Halide:
//
//     cv::rotate   (90 / 180 / 270)    -> ud_rotate     (pure data movement)
//     cv::cvtColor (CV_RGBA2BGR)       -> ud_rgba2bgr   (pure channel reorder)
//     convertTo + subtract + divide    -> ud_normalize  (normalize_image)
//
// cv::resize is intentionally NOT ported: OpenCV's fixed-point bilinear can
// not be matched bit-exactly by a floating-point Halide bilinear, so the
// resize stays on OpenCV to keep detection accuracy identical.
//
// The custom scalar loops (nv_convert_resize_rotate, get_bgr_pixel_yuv/yvu)
// contain NO OpenCV operation -- only a cv::Mat container -- so they need no
// Generator; the host code just swaps the container to Halide::Runtime::Buffer.
//
// This file is HOST-SIDE ONLY. It is compiled on a Linux/WSL desktop into a
// generator plugin; `gengen` then emits a cross-compiled static library +
// header for arm64-v8a. See halide_gen/Makefile and halide_gen/README.md.
//
// All image buffers are INTERLEAVED (channel innermost), matching cv::Mat
// CV_8UC3 / CV_32FC3 and Halide::Runtime::Buffer<T>::make_interleaved():
//     dim(0) = x  (stride = channels)
//     dim(1) = y  (stride = channels * width)
//     dim(2) = c  (stride = 1)
// =============================================================================

#include "Halide.h"
using namespace Halide;

// NOTE: there is deliberately NO Halide resize generator. cv::resize
// (INTER_LINEAR) uses fixed-point bilinear weights; a floating-point Halide
// bilinear would not be bit-exact, which could shift detection scores. The
// resize in the RGBA/BGR path is therefore kept on OpenCV (see
// image_utils.cpp::get_bgr_mat_from_buffer_hl). Only operations that are
// provably bit-exact are moved to Halide: normalize, rotate, rgba->bgr.

namespace {

// -----------------------------------------------------------------------------
// ud_rotate : 90 / 180 / 270 rotation -- replaces cv::rotate
// -----------------------------------------------------------------------------
// Replicates image_utils.cpp::rotate_image EXACTLY, including its (slightly
// counter-intuitive) angle->code mapping:
//     clockwise_angle 90  -> cv::ROTATE_90_COUNTERCLOCKWISE
//     clockwise_angle 180 -> cv::ROTATE_180
//     clockwise_angle 270 -> cv::ROTATE_90_CLOCKWISE
//
// Output extents (set by the host buffer):
//     angle 90/270 -> out is (in_h x in_w)
//     angle 180    -> out is (in_w x in_h)
class UDRotate : public Generator<UDRotate> {
public:
    Input<Buffer<uint8_t>>  in{"in", 3};      // [x, y, c]  c = 3
    Input<int>              in_w{"in_w"};
    Input<int>              in_h{"in_h"};
    Input<int>              angle{"angle"};   // 90 | 180 | 270
    Output<Buffer<uint8_t>> out{"out", 3};    // [x, y, c]  c = 3

    void generate() {
        Var x("x"), y("y"), c("c");

        Func src = BoundaryConditions::repeat_edge(in);

        // Inverse map: source coord for a given destination coord.
        Expr sx = select(angle == 90,  in_w - 1 - y,
                  select(angle == 180, in_w - 1 - x,
                                       /* 270 */ y));
        Expr sy = select(angle == 90,  x,
                  select(angle == 180, in_h - 1 - y,
                                       /* 270 */ in_h - 1 - x));

        out(x, y, c) = src(sx, sy, c);

        in.dim(0).set_stride(3);
        in.dim(2).set_stride(1).set_bounds(0, 3);
        out.dim(0).set_stride(3);
        out.dim(2).set_stride(1).set_bounds(0, 3);

        out.reorder(c, x, y).unroll(c).parallel(y);
    }
};

// -----------------------------------------------------------------------------
// ud_rgba2bgr : RGBA -> BGR -- replaces cv::cvtColor(CV_RGBA2BGR)
// -----------------------------------------------------------------------------
// Input buffer is interleaved RGBA (c = 4, order R,G,B,A). Output is
// interleaved BGR (c = 3): B = in(2), G = in(1), R = in(0); alpha dropped.
class UDRgba2Bgr : public Generator<UDRgba2Bgr> {
public:
    Input<Buffer<uint8_t>>  in{"in", 3};      // [x, y, c]  c = 4 (RGBA)
    Output<Buffer<uint8_t>> out{"out", 3};    // [x, y, c]  c = 3 (BGR)

    void generate() {
        Var x("x"), y("y"), c("c");

        out(x, y, c) = select(c == 0, in(x, y, 2),   // B
                       select(c == 1, in(x, y, 1),   // G
                                      in(x, y, 0))); // R

        in.dim(0).set_stride(4);
        in.dim(2).set_stride(1).set_bounds(0, 4);
        out.dim(0).set_stride(3);
        out.dim(2).set_stride(1).set_bounds(0, 3);

        out.reorder(c, x, y).unroll(c).vectorize(x, 8).parallel(y);
    }
};

// -----------------------------------------------------------------------------
// ud_normalize : (uint8 - mean) / scale -> float32
// -----------------------------------------------------------------------------
// Replaces the 3-channel branch of normalize_image:
//     uchar_image.convertTo(image, CV_32FC3);
//     image = image - cv_means;
//     cv::divide(image, cv_scales, image);
// Bit-exact with that path (per-element, no FMA contraction risk since each
// element is a single sub then a single div).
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

HALIDE_REGISTER_GENERATOR(UDRotate,   ud_rotate)
HALIDE_REGISTER_GENERATOR(UDRgba2Bgr, ud_rgba2bgr)
HALIDE_REGISTER_GENERATOR(UDNormalize, ud_normalize)
