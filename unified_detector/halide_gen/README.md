# halide_gen — AOT Halide ops for detector preprocessing

This folder builds the Halide replacements for the OpenCV operations used in
the **non-NEON detector preprocessing path**. It is a HOST-side build step:
you run it once on a Linux/WSL desktop, it cross-compiles static libraries
for `arm64-v8a`, and the Android NDK build links those in.

## What this replaces

Only operations that are **provably bit-exact** with their OpenCV counterpart
are ported to Halide:

| OpenCV call (original)              | Halide generator | AOT symbol         | Bit-exact? |
|-------------------------------------|------------------|--------------------|-----------|
| `convertTo` + subtract + `divide`   | `ud_normalize`   | `ud_normalize_aot` | yes (sub + div) |
| `cv::rotate` (90/180/270)           | `ud_rotate`      | `ud_rotate_aot`    | yes (pure data move) |
| `cv::cvtColor(CV_RGBA2BGR)`         | `ud_rgba2bgr`    | `ud_rgba2bgr_aot`  | yes (channel reorder) |

`cv::resize` is **intentionally NOT ported.** OpenCV's `INTER_LINEAR` uses
fixed-point bilinear weights; a floating-point Halide bilinear would not be
bit-exact, which could shift detection scores. The resize in the RGBA/BGR path
stays on `cv::resize` (see `image_utils.cpp::get_bgr_mat_from_buffer_hl`), so
detection accuracy is identical to the original pipeline.

The custom scalar loops (`nv_convert_resize_rotate`, `get_bgr_pixel_yuv/yvu`)
are **not** Halide pipelines — they contain no OpenCV operation, only a
`cv::Mat` container, which the host code swaps for `Halide::Runtime::Buffer`.

## Prerequisites

- A Linux or WSL machine (the generators link against `libHalide.so`).
- Halide **21.0.0** binary release — https://github.com/halide/Halide/releases
- `g++` with C++17, plus `make`.

## Build

```sh
export HALIDE_ROOT=/path/to/Halide-21.0.0
cd unified_detector/halide_gen
make all
```

Artifacts are written to `../third_party/halide/`:

```
third_party/halide/
  include/  ud_normalize_aot.h  ud_rotate_aot.h  ud_rgba2bgr_aot.h
            HalideBuffer.h      HalideRuntime.h
  libs/arm64-v8a/
            libud_normalize_aot.a   (carries the Halide runtime)
            libud_rotate_aot.a      (no_runtime)
            libud_rgba2bgr_aot.a    (no_runtime)
```

Only `libud_normalize_aot.a` bundles the Halide runtime; the other two are
emitted `no_runtime` and share it. **All three `.a` files must be linked.**

## Enable in the Android build

Edit `android/unified_detector_jni/src/jni/Android.mk` (the block is already
present, commented out — see `HALIDE_OPS_CHANGES.md`):

1. Uncomment the three `PREBUILT_STATIC_LIBRARY` modules.
2. In the `UnifiedDetector.camera.samsung` module add:
   ```make
   LOCAL_CFLAGS           += -DUSE_HALIDE_PREPROCESS
   LOCAL_STATIC_LIBRARIES += UD_NORMALIZE_AOT UD_ROTATE_AOT UD_RGBA2BGR_AOT
   ```
   (the Halide include path is already wired in unconditionally).

Do **not** define `-DUSE_HALIDE_PREPROCESS` until the `.a`/`.h` artifacts
physically exist — without them the wrapper falls back to OpenCV and the
build still succeeds (behavior identical to the unmodified codebase).

## Numerical notes

All three ported ops are **bit-exact** with their OpenCV counterparts:

- `ud_normalize` — one subtract then one divide per element, same as
  `normalize_image`'s 3-channel path.
- `ud_rotate` — pure index remap (no interpolation).
- `ud_rgba2bgr` — pure channel reorder (no arithmetic).

So enabling Halide does **not** change detector output — and therefore does
not change HOTA / MOTA / IDF1.
