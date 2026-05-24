# Makefile for AOT-compiling the detector preprocessing normalize op.
#
# Run on a Linux / WSL desktop with Halide installed -- NOT on the device.
#
#   export HALIDE_ROOT=/path/to/Halide-21.0.0
#   make all
#
# MINIMAL Halide build -- only one op is ported to Halide:
#     ud_normalize   <- convertTo + subtract + divide   (carries the runtime)
#
# Everything else on the active preprocessing path -- NEON intrinsics for
# NV21/NV12, cv::cvtColor + cv::resize + cv::rotate for RGBA/BGR -- stays on
# the original OpenCV / hand-tuned code paths. See the changeset doc for why.
#
# Output (consumed by the NDK build):
#   ../third_party/halide/libs/arm64-v8a/libud_normalize_aot.a   (+ runtime)
#   ../third_party/halide/include/ud_normalize_aot.h
#   ../third_party/halide/include/HalideBuffer.h
#   ../third_party/halide/include/HalideRuntime.h

HALIDE_ROOT ?= /home/test/agnik/Halide-21.0.0
HALIDE_INC  := $(HALIDE_ROOT)/include
HALIDE_LIB  := $(HALIDE_ROOT)/lib
HALIDE_BIN  := $(HALIDE_ROOT)/bin

OUT_DIR := ../third_party/halide/libs/arm64-v8a
INC_DIR := ../third_party/halide/include

TARGET := arm-64-android

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -fPIC -I$(HALIDE_INC)
LDFLAGS  := -L$(HALIDE_LIB) -lHalide -lz -ldl -lpthread -Wl,-rpath,$(HALIDE_LIB)

# ---- Step 1: build the generator plugin -----------------------------------
ud_ops_gen.so: ud_ops_generator.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@ $(LDFLAGS)

# ---- Step 2: run gengen to produce the static library + header ------------
aot: ud_ops_gen.so
	mkdir -p $(OUT_DIR) $(INC_DIR)
	LD_LIBRARY_PATH=$(HALIDE_LIB):$$LD_LIBRARY_PATH \
	  $(HALIDE_BIN)/gengen -p ./ud_ops_gen.so \
	  -g ud_normalize -o $(OUT_DIR) \
	  -e static_library,h target=$(TARGET) -f ud_normalize_aot
	mv $(OUT_DIR)/ud_normalize_aot.h $(INC_DIR)/

# ---- Step 3: copy the C++ runtime headers the wrapper needs ---------------
buffer_header:
	mkdir -p $(INC_DIR)
	cp $(HALIDE_INC)/HalideBuffer.h  $(INC_DIR)/
	cp $(HALIDE_INC)/HalideRuntime.h $(INC_DIR)/

all: aot buffer_header
	@echo ""
	@echo "================================================================"
	@echo "  Halide AOT artifact ready under ../third_party/halide/"
	@echo "    libs/arm64-v8a/libud_normalize_aot.a   (+ runtime)"
	@echo "    include/ud_normalize_aot.h"
	@echo "    include/HalideBuffer.h  include/HalideRuntime.h"
	@echo ""
	@echo "  Verify the runtime is bundled:"
	@echo "    ar t $(OUT_DIR)/libud_normalize_aot.a | grep -i runtime   # non-empty"
	@echo ""
	@echo "  Then enable -DUSE_HALIDE_PREPROCESS in android/.../Android.mk"
	@echo "================================================================"

clean:
	rm -f ud_ops_gen.so
	rm -rf $(OUT_DIR) $(INC_DIR)/ud_*_aot.h

.PHONY: all aot buffer_header clean
