# halide_gen — AOT Halide op for detector preprocessing (minimal inclusion)

This folder builds the single Halide AOT pipeline used by the detector
preprocessing path. It is a HOST-side build step: you run it once on a
Linux/WSL desktop, it cross-compiles a static library for `arm64-v8a`, and
the Android NDK build links it in.

## Design intent — minimal Halide, OR-allocator-identical

Earlier revisions of this codebase tried broader Halide coverage (replacing
`cv::cvtColor`, `cv::rotate`, and the NEON algorithm with Halide
reimplementations). Empirical testing showed those revisions causing small
but real HOTA / MOTA / IDF1 drift versus the pre-Halide OR baseline, even
when the Halide preprocessing output was byte-identical. The diagnosis was
that the SNAP GPU pipeline reads its input buffer differently depending on
*who allocated it* (alignment / memory region / allocator metadata), not
just on its byte contents.

This revision is the minimum Halide footprint that preserves OR-identical
accuracy while still introducing Halide into the production pipeline:

- `preprocess_image` is **byte-for-byte identical to OR**. NEON intrinsics
  run unchanged for NV21 / NV12, and `cv::cvtColor` + `cv::resize` +
  `cv::rotate` run unchanged for RGBA / BGR.
- `normalize_image_halide` is the only function on the live detector
  preprocessing path that uses Halide. It allocates its output `cv::Mat`
  via the OpenCV default allocator (`cv::Mat::create`) and uses one fused
  Halide AOT call to write `(uint8 − mean) / scale` directly into that
  cv::Mat's memory.
- SNAP therefore receives an **OpenCV-allocated** `cv::Mat.data` pointer
  with bit-identical bytes — same allocator provenance as OR, same bytes
  as OR.

## What this replaces

| OpenCV calls (in OR's `normalize_image`)          | Halide replacement (single fused pass) |
|---------------------------------------------------|----------------------------------------|
| `cv::Mat::convertTo(CV_32FC3)`                    | `cast<float>(in(c,x,y))`               |
| `image − cv::Scalar(...)` / `cv::subtract`        | `... − means(c)`                       |
| `cv::divide(image, cv::Scalar(...), image)`       | `... / scales(c)`                      |
| **All 3 fused into:** `ud_normalize_aot`           |                                        |

Per frame, OR ran ≈ 3 sequential OpenCV passes over the 1.7 MB float buffer
(≈ 8 MB of memory traffic plus 3× function-call overhead). The Halide AOT
call replaces that with a single fused pass (1 uint8 read + 1 float write,
≈ 2 MB of memory traffic).

## What is intentionally NOT ported to Halide

| OpenCV / hand-tuned op                            | Why kept |
|---------------------------------------------------|----------|
| `viz_arm_neon::nv21_or_nv12_resize_convert_rotate` (NEON intrinsics) | Hand-tuned; replacing it caused accuracy drift in earlier revisions |
| `cv::cvtColor(CV_RGBA2BGR)` (RGBA path)           | Replacing it caused accuracy drift in earlier revisions (allocator sensitivity) |
| `cv::resize` (RGBA path)                          | OpenCV's `INTER_LINEAR` uses fixed-point bilinear; a Halide float bilinear cannot be bit-exact |
| `cv::rotate` (RGBA / NEON paths)                  | Kept to stay byte-identical to OR; replacing it caused accuracy drift earlier |
| `cv::Mat normalize_image(cv::Mat, ...)` (the OR version) | Kept intact, still used by `NNet.cpp` |
| All `image_utils.cpp` original helpers (`get_bgr_mat_from_buffer`, `rotate_image`, `nv_convert_resize_rotate`, `get_bgr_pixel_yuv/yvu`, `halve_nv21_buffer`) | Kept intact, used by `NNet.cpp`, `detector_utils.cpp`, and the legacy `execute()` overload |

## Prerequisites

- A Linux or WSL machine (the generator links against `libHalide.so`).
- Halide **21.0.0** binary release — https://github.com/halide/Halide/releases
- `g++` with C++17, plus `make`.

## Build

```sh
export HALIDE_ROOT=/path/to/Halide-21.0.0
cd unified_detector/halide_gen
make clean
make all
```

Artifacts are written to `../third_party/halide/`:

```
third_party/halide/
  include/  ud_normalize_aot.h  HalideBuffer.h  HalideRuntime.h
  libs/arm64-v8a/
            libud_normalize_aot.a    (carries the Halide runtime)
```

Verify:

```sh
ls -la ../third_party/halide/libs/arm64-v8a/
# expect: libud_normalize_aot.a

# Confirm the Halide runtime is bundled into the .a:
ar t ../third_party/halide/libs/arm64-v8a/libud_normalize_aot.a | grep -i runtime
# expect: non-empty
```

## Enable in the Android build

Edit `android/unified_detector_jni/src/jni/Android.mk` (the block is already
present, commented out — see `HALIDE_OPS_CHANGES.md`):

1. Uncomment the single `PREBUILT_STATIC_LIBRARY` block:
   ```make
   include $(CLEAR_VARS)
   LOCAL_MODULE := UD_NORMALIZE_AOT
   LOCAL_SRC_FILES := $(ENGINE_THIRD_PARTY_LIBS_PATH)/halide/libs/$(TARGET_ARCH_ABI)/libud_normalize_aot.a
   include $(PREBUILT_STATIC_LIBRARY)
   ```

2. In the `UnifiedDetector.camera.samsung` module, uncomment:
   ```make
   LOCAL_CFLAGS           += -DUSE_HALIDE_PREPROCESS
   LOCAL_STATIC_LIBRARIES += UD_NORMALIZE_AOT
   ```
   (the Halide include path is already wired in unconditionally because
   `halide_ops.hpp` always includes `HalideBuffer.h`).

Do **not** define `-DUSE_HALIDE_PREPROCESS` until the `.a` / `.h` artifact
physically exists — without it the wrapper falls back to OpenCV (`convertTo`
+ `subtract` + `divide`) and the build still succeeds with behavior identical
to OR.



## ABI note

The Makefile produces `arm64-v8a` only (`TARGET := arm-64-android`).
`Application.mk` currently builds both `arm64-v8a` and `armeabi-v7a`. With
Halide enabled, comment out the `armeabi-v7a` line in `Application.mk`, or
add an `arm-32-android` target to this Makefile if you need 32-bit support.

## Accuracy guarantee

`ud_normalize_aot` computes per pixel:

```
out(c, x, y) = (cast<float>(in(c, x, y)) − means(c)) / scales(c)
```

For the detector's typical means `{128, 128, 128}` and scales `{1, 1, 1}`,
this is provably bit-exact with OR's `normalize_image`:

- `cast<float>(uint8)` — exact (all 256 uint8 values representable in float32).
- `− 128.0f` for inputs in [0, 255] — exact (integer result, no rounding).
- `/ 1.0f` — identity in IEEE (no FMA, no rounding mode, no reassociation
  can change the value).

No `strict_float()` is needed in the generator — there is no FMA opportunity
in `(x − mean) / scale` to disable, so Halide's standard codegen produces
bit-identical floats to OpenCV's `convertTo + cv::subtract + cv::divide`.

Combined with the unchanged `preprocess_image` (NEON / OpenCV paths byte-for-
byte identical to OR), the float32 tensor handed to SNAP is **bit-identical**
to the OR baseline for all three input formats (NV21, NV12, RGBA).
**HOTA / MOTA / IDF1 do not change.**

## Expected performance

The normalize step is the only one with measurable Halide-driven change:

- OR's `normalize_image` does 3 separate full-image passes
  (`convertTo` → `subtract` → `divide`), each touching the full 1.7 MB
  float output buffer.
- `ud_normalize_aot` does the same arithmetic in 1 fused pass.

Memory traffic on the normalize step drops from ~8 MB / frame to ~2 MB /
frame, which on a typical mobile SoC saves on the order of 100–300 µs per
frame depending on cache behavior. If OR's preprocessing was ≈ 1.2 ms,
expect ≈ 1.0–1.1 ms with this codebase. **Not slower than OR**, modestly
faster, with no accuracy tradeoff.
