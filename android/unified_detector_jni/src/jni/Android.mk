LOCAL_PATH := $(call my-dir)
ENGINE_BASE_PATH 				:= $(LOCAL_PATH)/../../../../unified_detector
ENGINE_SRC_PATH 				:= $(ENGINE_BASE_PATH)/src
ENGINE_THIRD_PARTY_LIBS_PATH 	:= $(ENGINE_BASE_PATH)/third_party
THIRD_PARTY_LIBS_PATH 			:= $(LOCAL_PATH)/../../third_party

#INCLUDE PATHS
OPENCV_INC_PATH 		:= $(THIRD_PARTY_LIBS_PATH)/pcv340/include
STL_INCLUDE 			:= $(THIRD_PARTY_LIBS_PATH)/stl_libc++/include/libcxx_inc
JSON_CPP_INCLUDE 		:= $(ENGINE_THIRD_PARTY_LIBS_PATH)/json
DL_INTERFACE_INCLUDE 	:= $(ENGINE_THIRD_PARTY_LIBS_PATH)/DLInterface/include/
EIGEN_CPP_INCLUDE       := $(ENGINE_THIRD_PARTY_LIBS_PATH)/Eigen/
IMAGE_SEGMENTER_INCLUDE := $(ENGINE_BASE_PATH)/include/unified_detector
ENGINE_CORE_INCLUDE 	:= $(ENGINE_SRC_PATH)/core
ENGINE_SRC_INCLUDE	 	:= $(ENGINE_SRC_PATH)/
ENGINE_TRACKER_INCLUDE  := $(ENGINE_SRC_PATH)/detector/tracker
HALIDE_INC_PATH 		:= $(ENGINE_THIRD_PARTY_LIBS_PATH)/halide/include
#HOTA_SRC_INCLUDE		:= $(ENGINE_SRC_PATH)/utils/hota
#------------------------------------------------------
include $(CLEAR_VARS)
LOCAL_MODULE := OPENCV_HQ
LOCAL_LDLIBS := -llog
LOCAL_SRC_FILES := $(THIRD_PARTY_LIBS_PATH)/pcv340/libs/$(TARGET_ARCH_ABI)/libOpenCv.camera.samsung.so
# LOCAL_SRC_FILES := $(THIRD_PARTY_LIBS_PATH)/opencv340/libs/$(TARGET_ARCH_ABI)/libOpenCv_clang.so
include $(PREBUILT_SHARED_LIBRARY)

#------------------------------------------------------
include $(CLEAR_VARS)
LOCAL_MODULE := STL_LIBC++
LOCAL_LDLIBS := -llog
LOCAL_SRC_FILES := $(THIRD_PARTY_LIBS_PATH)/stl_libc++/libs/$(TARGET_ARCH_ABI)/libc++.so
include $(PREBUILT_SHARED_LIBRARY)

#------------------------------------------------------
# Halide AOT preprocessing ops (detector preprocessing path).
# UNCOMMENT the three prebuilt blocks below AND the two marked lines inside the
# UnifiedDetector.camera.samsung module ONCE the AOT artifacts exist under
# unified_detector/third_party/halide/libs/$(TARGET_ARCH_ABI)/ -- generate
# them with unified_detector/halide_gen/Makefile (see its README.md).
# Until then the engine builds fine with the OpenCV fallback and behavior is
# identical to the unmodified codebase. The Halide INCLUDE path is added
# unconditionally below because image_utils.hpp always includes HalideBuffer.h.
#
# include $(CLEAR_VARS)
# LOCAL_MODULE := UD_NORMALIZE_AOT
# LOCAL_SRC_FILES := $(ENGINE_THIRD_PARTY_LIBS_PATH)/halide/libs/$(TARGET_ARCH_ABI)/libud_normalize_aot.a
# include $(PREBUILT_STATIC_LIBRARY)
#
# include $(CLEAR_VARS)
# LOCAL_MODULE := UD_ROTATE_AOT
# LOCAL_SRC_FILES := $(ENGINE_THIRD_PARTY_LIBS_PATH)/halide/libs/$(TARGET_ARCH_ABI)/libud_rotate_aot.a
# include $(PREBUILT_STATIC_LIBRARY)
#
# include $(CLEAR_VARS)
# LOCAL_MODULE := UD_RGBA2BGR_AOT
# LOCAL_SRC_FILES := $(ENGINE_THIRD_PARTY_LIBS_PATH)/halide/libs/$(TARGET_ARCH_ABI)/libud_rgba2bgr_aot.a
# include $(PREBUILT_STATIC_LIBRARY)

#------------------------------------------------------
include $(CLEAR_VARS)

LOCAL_MODULE := UnifiedDetector.camera.samsung
LOCAL_ARM_MODE := arm

# ifeq ($(TARGET_ARCH_ABI), arm64-v8a)
	# LOCAL_CFLAGS += -march=armv8-a
	# LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_SYSTEM='"/system/lib64/libDLInterface_aidl.camera.samsung.so"'
	# LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_VENDOR='"/vendor/lib64/libDLInterface.camera.samsung.so"'
	# LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_VENDOR='"libDLInterface.camera.samsung.so"' 
# else
	# LOCAL_CFLAGS += -mfpu=neon -march=armv7-a -DSS_NEON_ASSEMBLY -Da32_build
	# LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_SYSTEM='"/system/lib/libDLInterface_aidl.camera.samsung.so"'
	# LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_VENDOR='"/vendor/lib/libDLInterface.camera.samsung.so"'
# endif

ifeq ($(TARGET_ARCH_ABI), arm64-v8a)
    LOCAL_CFLAGS += -march=armv8-a
    LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_SYSTEM_HIDL='"/system/lib64/libDLInterface_hidl.camera.samsung.so"'
    LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_SYSTEM_AIDL='"/system/lib64/libDLInterface_aidl.camera.samsung.so"'
    LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_VENDOR='"/vendor/lib64/libDLInterface.camera.samsung.so"' 
    #LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_VENDOR='"libDLInterface.camera.samsung.so"' 
else
    LOCAL_CFLAGS += -mfpu=neon -march=armv7-a -DSS_NEON_ASSEMBLY -Da32_build
    LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_SYSTEM_HIDL='"/system/lib/libDLInterface_hidl.camera.samsung.so"'
    LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_SYSTEM_AIDL='"/system/lib/libDLInterface_aidl.camera.samsung.so"'
    LOCAL_CFLAGS += -DDLINTERFACELIBLOCATION_VENDOR='"/vendor/lib/libDLInterface.camera.samsung.so"'
endif


LOCAL_CFLAGS += -D__android__
LOCAL_CFLAGS += -D__ISEG_VERSION__='"v1"'
LOCAL_CFLAGS += -D__UNIFIED_DETECTOR_VERSION__=v1.6.7
LOCAL_CFLAGS += -DLIBBUILDMODE='"default"'

#LOCAL_CFLAGS += -DUSE_NHWC_TENSOR  
LOCAL_CFLAGS += -fno-var-tracking
#LOCAL_CFLAGS += -DTESTING
#LOCAL_CFLAGS += -DSQA_ANALYSIS
#LOCAL_CFLAGS += -DTILING
#LOCAL_CFLAGS += -mfpu=neon
LOCAL_CFLAGS += -DANDROID_ARM_NEON=TRUE
# Halide AOT preprocessing: UNCOMMENT once third_party/halide/ artifacts exist.
#LOCAL_CFLAGS += -DUSE_HALIDE_PREPROCESS
LOCAL_CFLAGS += -Wno-non-c-typedef-for-linkage
LOCAL_CFLAGS += -Wno-return-type-c-linkage
#LOCAL_CFLAGS += -Wvla-cxx-extension
LOCAL_CFLAGS += -Wvla-extension
LOCAL_CFLAGS += -fstack-protector-strong
LOCAL_CFLAGS += -O3
#LOCAL_CFLAGS += -DDUMPBOX
#LOCAL_CLANG_TIDY := true
#LOCAL_CLANG_TIDY_FLAGS := -format-style=file
#LOCAL_LDFLAGS := -fuse-ld=gold
LOCAL_LDFLAGS := -fuse-ld=lld
LOCAL_LDLIBS := -lz -llog -lc -pthread
#LOCAL_LDFLAGS += "-Wl,-z,max-page-size=16384"
LOCAL_LDFLAGS += "-Wl,-z,max-page-size=16384,-O3"

ifeq ($(TARGET_ARCH_ABI), arm64-v8a)
# LOCAL_CFLAGS += -DLIBBUILDMODE='"hwasan"'
# LOCAL_CFLAGS += -fsanitize=hwaddress -fno-omit-frame-pointer
# LOCAL_LDFLAGS += -fsanitize=hwaddress
endif

LOCAL_SHARED_LIBRARIES += OPENCV_HQ
LOCAL_SHARED_LIBRARIES += STL_LIBC++
# Halide AOT preprocessing: UNCOMMENT once third_party/halide/ artifacts exist.
#LOCAL_STATIC_LIBRARIES += UD_NORMALIZE_AOT UD_ROTATE_AOT UD_RGBA2BGR_AOT

LOCAL_C_INCLUDES := $(OPENCV_INC_PATH) \
					$(JSON_CPP_INCLUDE) \
					$(DL_INTERFACE_INCLUDE) \
					$(EIGEN_CPP_INCLUDE)\
					$(IMAGE_SEGMENTER_INCLUDE) \
					$(ENGINE_CORE_INCLUDE) \
					$(ENGINE_SRC_INCLUDE) \
					$(ENGINE_TRACKER_INCLUDE) \
					$(STL_INCLUDE) \
					$(HALIDE_INC_PATH)

FILE_LIST := $(wildcard $(ENGINE_SRC_PATH)/*.cpp)
FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/*.cpp)
FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/**/*.cpp)
FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/**/**/*.cpp)
FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/**/**/**/*.cpp)
#FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/**/*.c)
FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/*.cc)
FILE_LIST += $(wildcard $(ENGINE_SRC_PATH)/**/**/*.cc)
LOCAL_SRC_FILES := $(FILE_LIST:$(LOCAL_PATH)/%=%)
include $(BUILD_SHARED_LIBRARY)

#------------------------------------------------------
include $(CLEAR_VARS)
LOCAL_MODULE := SceneSegmenterJNI
LOCAL_ARM_MODE := arm

LOCAL_CFLAGS += -D__android__
LOCAL_CFLAGS += -D__ISEGJNI_VERSION__='"v1"'
LOCAL_CFLAGS += -DLIBBUILDMODE='"default"'
LOCAL_CFLAGS += -Wno-non-c-typedef-for-linkage
LOCAL_CFLAGS += -Wno-return-type-c-linkage
#LOCAL_CFLAGS += -Wvla-cxx-extension
LOCAL_CFLAGS += -Wvla-extension
LOCAL_CFLAGS += -fstack-protector-strong

#LOCAL_LDFLAGS := -fuse-ld=gold
LOCAL_LDFLAGS := -fuse-ld=lld
LOCAL_LDLIBS := -lz -llog -lc -pthread
LOCAL_LDFLAGS += "-Wl,-z,max-page-size=16384"

LOCAL_SHARED_LIBRARIES += OPENCV_HQ
LOCAL_SHARED_LIBRARIES += UnifiedDetector.camera.samsung
LOCAL_SHARED_LIBRARIES += STL_LIBC++

LOCAL_C_INCLUDES := $(OPENCV_INC_PATH) \
					$(JSON_CPP_INCLUDE) \
					$(STL_INCLUDE) \
					$(IMAGE_SEGMENTER_INCLUDE) \
					$(ENGINE_CORE_INCLUDE) \
					$(HALIDE_INC_PATH)

LOCAL_SRC_FILES := $(LOCAL_PATH)/jni_wrapper_utils.cpp $(LOCAL_PATH)/UnifiedDetectorJNI.cpp
#LOCAL_SRC_FILES := $(wildcard $(ENGINE_SRC_PATH)/**/**/*.c) $(LOCAL_PATH)/jni_wrapper_utils.cpp $(LOCAL_PATH)/ImageSegmenterJNI.cpp
include $(BUILD_SHARED_LIBRARY)
