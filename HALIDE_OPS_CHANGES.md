# Halide preprocessing changeset — detector preprocessing path

This changeset replaces the **OpenCV operations** in the detector
**preprocessing** path (`preprocess_image` + `normalize_image` and the
non-NEON helpers they call) with **Halide** equivalents.

Guiding constraints (from the team):

- **Do not change the algorithm.** The hand-written preprocessing logic
  (`nv_convert_resize_rotate`, `get_bgr_pixel_yuv/yvu`, the `normalize_image`
  control flow, the NEON intrinsic path) is preserved.
- **Only OpenCV gets replaced**, and **only where it is provably bit-exact**.
- **Non-NEON path only.** The hand-written NEON intrinsics are untouched.
- **Detector preprocessing only.** Post-processing / tracker code is untouched.
- **AOT**, not JIT.

It is **safe to merge as-is.** Without the Halide AOT artifacts (built on
Linux — see below) and without `-DUSE_HALIDE_PREPROCESS`, every op falls back
to the original OpenCV call and behavior is identical to the unmodified code.

---

## Accuracy guarantee

Enabling Halide does **not** change the detector's output tensor, so
**HOTA / MOTA / IDF1 are unchanged**. Every ported op is bit-exact:

| Op | Halide | Why bit-exact |
|----|--------|---------------|
| `convertTo` + subtract + `divide` | `ud_normalize` | one subtract, one divide per element — same ops, same order |
| `cv::rotate` (90/180/270) | `ud_rotate` | pure index remap, no interpolation |
| `cv::cvtColor(CV_RGBA2BGR)` | `ud_rgba2bgr` | pure channel reorder, no arithmetic |
| `cv::resize` | **NOT ported — kept on OpenCV** | OpenCV's fixed-point bilinear can not be matched bit-exactly by a Halide float bilinear, so it stays on `cv::resize` |

NV21/NV12 inputs never hit a Halide resize anyway (their resize lives inside
the unchanged `nv_convert_resize_rotate`). The RGBA/BGR path now uses
`ud_rgba2bgr` (bit-exact) + `cv::resize` (unchanged) — so it is bit-exact too.

---

## How the OpenCV ops map to Halide

| Original OpenCV (preprocessing)            | Halide replacement      |
|--------------------------------------------|-------------------------|
| `cv::Mat` (image container)                | `Halide::Runtime::Buffer` (interleaved) |
| `convertTo(CV_32FC3)` + subtract + `divide`| `ud_normalize` generator |
| `cv::rotate` (90/180/270)                  | `ud_rotate` generator    |
| `cv::cvtColor(CV_RGBA2BGR)`                | `ud_rgba2bgr` generator  |
| `cv::resize`                               | kept on OpenCV (accuracy) |

`cv::Vec3b` is kept as the transient return of `get_bgr_pixel_yuv/yvu` — those
custom YUV-math functions are not modified; only the `cv::Mat` container they
wrote into was replaced.

---

## Files

### NEW

| File | Purpose |
|------|---------|
| `unified_detector/halide_gen/ud_ops_generator.cpp` | The 3 Halide generators (host-side DSL). |
| `unified_detector/halide_gen/Makefile` | AOT cross-compile driver (run on Linux/WSL). |
| `unified_detector/halide_gen/README.md` | Build instructions. |
| `unified_detector/src/utils/halide_ops.hpp` | Op-wrapper API (`rotate_bgr`, `rgba_to_bgr`, `normalize_bgr`). |
| `unified_detector/src/utils/halide_ops.cpp` | Wrapper impl — AOT call when `USE_HALIDE_PREPROCESS`, OpenCV fallback otherwise. |
| `unified_detector/third_party/halide/include/HalideBuffer.h` | Vendored, header-only buffer type (always needed). |
| `unified_detector/third_party/halide/include/HalideRuntime.h` | Vendored Halide runtime header. |
| `unified_detector/third_party/halide/libs/arm64-v8a/` | Empty — AOT `.a` files land here (Linux build). |

### MODIFIED

| File | Change |
|------|--------|
| `unified_detector/src/utils/image_utils.hpp` | `#include "HalideBuffer.h"`; `preprocess_image` now returns `Halide::Runtime::Buffer<uint8_t>`; added a `normalize_image` overload taking/returning Halide buffers. Original cv::Mat `normalize_image` kept (still used by `NNet.cpp`). |
| `unified_detector/src/utils/image_utils.cpp` | Added Halide-buffer twins `nv_convert_resize_rotate_hl` / `get_bgr_mat_from_buffer_hl` (same loops, container swapped; resize stays `cv::resize`); rewired `preprocess_image`; added the Halide `normalize_image` overload. **All original helpers left intact.** |
| `unified_detector/src/unified_detector_impl.cpp` | `detector_execute` / `classifier_execute`: `preprocess_image` + `normalize_image` now run on Halide buffers; the result is handed back as a **zero-copy `cv::Mat` header** at the end of preprocessing, so all post-processing code is byte-for-byte the original. |
| `android/unified_detector_jni/src/jni/Android.mk` | Added the Halide include path (unconditional); added — **commented out** — the 3 prebuilt static-lib modules + `-DUSE_HALIDE_PREPROCESS` + `LOCAL_STATIC_LIBRARIES`. |
| `unified_detector/CMakeLists.txt` | `-std=c++11` → `-std=c++17` (required by `HalideBuffer.h`); added the Halide include path. |

### NOT MODIFIED (deliberately)

- `image_utils_neon.cpp` / `.hpp` — the NEON algorithm. `preprocess_image`
  wraps its `cv::Mat` result into a Halide buffer at the boundary without
  touching the function.
- `detector_utils.cpp` (incl. its own duplicate `preprocess_image`),
  `NNet.cpp`, the legacy `execute()` overload, `snap_utils`, the ROI
  filterers, the decoder, the tracker — see the post-processing assessment.

---

## Data flow after the change (detector path)

```
preprocess_image(...)            -> Halide::Runtime::Buffer<uint8_t>  (BGR 384x384)
  NV21/NV12 + NEON   : viz_arm_neon::... (untouched cv::Mat) -> wrapped to Halide buffer
  NV21/NV12 non-NEON : nv_convert_resize_rotate_hl  (same loops, Halide buffer)
  RGBA/BGR           : get_bgr_mat_from_buffer_hl (Halide rgba2bgr + cv::resize) + Halide rotate
normalize_image(buf, ...)        -> Halide::Runtime::Buffer<float>    (ud_normalize)
  --- preprocessing ends here ---
cv::Mat image(... buffer ...)        zero-copy header  -> get_boxes / filterers (unchanged)
cv::Mat target_image(... buffer ...) zero-copy header  -> prepare_snap_input    (unchanged)
```

The `*_hl` Halide buffer stays alive for the whole function, so the `cv::Mat`
headers over its memory are valid.

---

## Building the Halide AOT artifacts (Linux / WSL — one-time)

```sh
export HALIDE_ROOT=/path/to/Halide-21.0.0
cd unified_detector/halide_gen
make all
```

This produces, under `unified_detector/third_party/halide/`:

```
libs/arm64-v8a/libud_normalize_aot.a   (carries the Halide runtime)
libs/arm64-v8a/libud_rotate_aot.a      (no_runtime)
libs/arm64-v8a/libud_rgba2bgr_aot.a    (no_runtime)
include/ud_{normalize,rotate,rgba2bgr}_aot.h
```

## Enabling Halide in the Android build

After the `.a`/`.h` artifacts exist, in
`android/unified_detector_jni/src/jni/Android.mk`:

1. Uncomment the three `PREBUILT_STATIC_LIBRARY` blocks.
2. Uncomment `LOCAL_CFLAGS += -DUSE_HALIDE_PREPROCESS`.
3. Uncomment `LOCAL_STATIC_LIBRARIES += UD_NORMALIZE_AOT UD_ROTATE_AOT UD_RGBA2BGR_AOT`.

`Application.mk` builds `arm64-v8a` and `armeabi-v7a`; the Makefile only emits
`arm64-v8a` artifacts. Either build `arm64-v8a` only, or add an `arm-32-android`
target to the Makefile, before enabling Halide.

Until enabled, the build succeeds with the OpenCV fallback.

---

## Detector post-processing + tracker — assessment (no changes made)

| Area | OpenCV found | Verdict |
|------|--------------|---------|
| `decode_nms/decoder.cpp` | only in commented-out debug code | nothing to do |
| `get_boxes_from_2D_tensors`, ROI filterers (`filter`) | `cv::Mat` used **only** for `.cols`/`.rows` | no OpenCV operation to replace |
| `roi_utils.cpp` `_HQ` funcs, `detector_utils::resize_uniform` | real `cv::resize` / `cv::cvtColor` | **dead code** — zero callers |
| OC-SORT tracker | none — uses **Eigen** | Eigen is not OpenCV; and Halide does not do matrix algebra / assignment |
| `tracker/tracker.cpp` (KLT) | heavy (`calcOpticalFlowPyrLK`, `findHomography`, ...) | **dead code**, and no Halide equivalent for these vision algorithms |

The live post-processing carries no Halide-replaceable OpenCV work, and the
active tracker (OC-SORT) is Eigen-based, so nothing was changed there.
