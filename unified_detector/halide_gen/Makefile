# Makefile for AOT-compiling the detector preprocessing Halide ops.
#
# Run on a Linux / WSL desktop with Halide installed -- NOT on the device.
#
#   export HALIDE_ROOT=/path/to/Halide-21.0.0
#   make all
#
# Three ops are built -- ONLY operations that are provably bit-exact with their
# OpenCV counterpart are ported to Halide:
#     ud_normalize   <- convertTo + subtract + divide   (carries the runtime)
#     ud_rotate      <- cv::rotate   (90/180/270)        (no_runtime)
#     ud_rgba2bgr    <- cv::cvtColor(CV_RGBA2BGR)        (no_runtime)
#
# cv::resize is deliberately NOT ported -- OpenCV's fixed-point bilinear can not
# be matched bit-exactly by a Halide bilinear, so the RGBA/BGR resize stays on
# OpenCV (keeps detection accuracy identical).
#
# Only ud_normalize bundles the Halide runtime; the other two are emitted with
# the `no_runtime` target feature and share it. Keep all three .a files linked.
#
# Outputs (consumed by the NDK build):
#   ../third_party/halide/libs/arm64-v8a/libud_normalize_aot.a   (+ runtime)
#   ../third_party/halide/libs/arm64-v8a/libud_rotate_aot.a      (no_runtime)
#   ../third_party/halide/libs/arm64-v8a/libud_rgba2bgr_aot.a    (no_runtime)
#   ../third_party/halide/include/ud_{normalize,rotate,rgba2bgr}_aot.h
#   ../third_party/halide/include/HalideBuffer.h
#   ../third_party/halide/include/HalideRuntime.h

HALIDE_ROOT ?= /home/test/agnik/Halide-21.0.0
HALIDE_INC  := $(HALIDE_ROOT)/include
HALIDE_LIB  := $(HALIDE_ROOT)/lib
HALIDE_BIN  := $(HALIDE_ROOT)/bin

# AOT artifacts land here -- relative to this Makefile.
OUT_DIR := ../third_party/halide/libs/arm64-v8a
INC_DIR := ../third_party/halide/include

# arm-64-android = ARMv8.0-a baseline, no extra feature flags.
TARGET := arm-64-android

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -fPIC -I$(HALIDE_INC)
LDFLAGS  := -L$(HALIDE_LIB) -lHalide -lz -ldl -lpthread -Wl,-rpath,$(HALIDE_LIB)

# ---- Step 1: build the generator plugin (all generators in one .so) -------
ud_ops_gen.so: ud_ops_generator.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@ $(LDFLAGS)

# ---- Step 2: run gengen once per op ---------------------------------------
# ud_normalize is built FIRST and carries the Halide runtime. The other two
# are built with target=...-no_runtime so they do not emit a duplicate runtime.
aot: ud_ops_gen.so
	mkdir -p $(OUT_DIR) $(INC_DIR)
	LD_LIBRARY_PATH=$(HALIDE_LIB):$$LD_LIBRARY_PATH \
	  $(HALIDE_BIN)/gengen -p ./ud_ops_gen.so \
	  -g ud_normalize -o $(OUT_DIR) \
	  -e static_library,h target=$(TARGET) -f ud_normalize_aot
	LD_LIBRARY_PATH=$(HALIDE_LIB):$$LD_LIBRARY_PATH \
	  $(HALIDE_BIN)/gengen -p ./ud_ops_gen.so \
	  -g ud_rotate -o $(OUT_DIR) \
	  -e static_library,h target=$(TARGET)-no_runtime -f ud_rotate_aot
	LD_LIBRARY_PATH=$(HALIDE_LIB):$$LD_LIBRARY_PATH \
	  $(HALIDE_BIN)/gengen -p ./ud_ops_gen.so \
	  -g ud_rgba2bgr -o $(OUT_DIR) \
	  -e static_library,h target=$(TARGET)-no_runtime -f ud_rgba2bgr_aot
	mv $(OUT_DIR)/ud_normalize_aot.h $(INC_DIR)/
	mv $(OUT_DIR)/ud_rotate_aot.h    $(INC_DIR)/
	mv $(OUT_DIR)/ud_rgba2bgr_aot.h  $(INC_DIR)/

# ---- Step 3: copy the C++ runtime headers the wrapper needs ---------------
buffer_header:
	mkdir -p $(INC_DIR)
	cp $(HALIDE_INC)/HalideBuffer.h  $(INC_DIR)/
	cp $(HALIDE_INC)/HalideRuntime.h $(INC_DIR)/

all: aot buffer_header
	@echo ""
	@echo "================================================================"
	@echo "  Halide AOT ops ready under ../third_party/halide/"
	@echo "    libs/arm64-v8a/libud_normalize_aot.a   (+ runtime)"
	@echo "    libs/arm64-v8a/libud_rotate_aot.a      (no_runtime)"
	@echo "    libs/arm64-v8a/libud_rgba2bgr_aot.a    (no_runtime)"
	@echo "    include/ud_{normalize,rotate,rgba2bgr}_aot.h"
	@echo "    include/HalideBuffer.h  include/HalideRuntime.h"
	@echo ""
	@echo "  Verify the runtime lives ONLY in the normalize .a:"
	@echo "    ar t $(OUT_DIR)/libud_normalize_aot.a | grep -i runtime   # non-empty"
	@echo "    ar t $(OUT_DIR)/libud_rotate_aot.a    | grep -i runtime   # empty"
	@echo ""
	@echo "  Then enable -DUSE_HALIDE_PREPROCESS in android/.../Android.mk"
	@echo "================================================================"

clean:
	rm -f ud_ops_gen.so
	rm -rf $(OUT_DIR) $(INC_DIR)/ud_*_aot.h

.PHONY: all aot buffer_header clean
