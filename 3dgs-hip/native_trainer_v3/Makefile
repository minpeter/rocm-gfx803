# Native ROCm HIP 3DGS / 2DGS Trainer v3 for AMD Polaris (gfx803)
# Zero PyTorch / Zero CUDA build using ROCm 6.4.4 hipcc directly.
#
# Overridable variables (pass on CLI, e.g. `make OPENSPLAT_VENDOR=/path/to/OpenSplat/vendor`):
#   ROCM_DIR         - ROCm 6.4.4 installation prefix (default: /opt/rocm-6.4.4)
#   HIPCC            - ROCm 6.4.4 hipcc compiler (default: $(ROCM_DIR)/bin/hipcc)
#   ARCH             - AMDGPU target architecture (default: gfx803 for Polaris RX 570/580)
#   OPENSPLAT_VENDOR - Path to OpenSplat's `vendor/` directory providing:
#                        - tinyglm/   (header-only CUDA/HIP-compatible glm math: tinyglm.hpp)
#                        - nanoflann/ (header-only KD-tree for k-NN initial scale: nanoflann.hpp)
#                        - nlohmann/  (header-only JSON I/O: nlohmann/json.hpp)
#                      Clone from https://github.com/pierotofy/OpenSplat and point to its `vendor/` dir.
#   ROCM_LOCAL_INC   - Path containing ROCm 6.4.4 `hipcub/` and `rocprim/` headers
#                      (required by hip_3dgs_v3.hip for DeviceScan & DoubleBuffer DeviceRadixSort).
#                      Defaults to `./rocm_headers/opt/rocm-6.4.4/include` if present, otherwise `$(ROCM_DIR)/include`.

ROCM_DIR         ?= /opt/rocm-6.4.4
HIPCC            ?= $(ROCM_DIR)/bin/hipcc
ARCH             ?= gfx803
OPENSPLAT_VENDOR ?= ../../../OpenSplat/vendor
ROCM_LOCAL_INC   ?= $(if $(wildcard ./rocm_headers/opt/rocm-6.4.4/include),./rocm_headers/opt/rocm-6.4.4/include,$(ROCM_DIR)/include)

# Polaris (gfx803) consumer SKUs execute v_fma_f32 at 1/4 rate vs full-rate v_mac_f32/v_mad_f32,
# and IEEE-rounded FP32 divide/sqrt emits 5x v_fma_f32 + 2x HW_REG_MODE stalls per op.
# -ffp-contract=off -fno-hip-fp32-correctly-rounded-divide-sqrt keeps full-rate v_mac/v_mad/v_rcp/v_sqrt
# with 0 VGPR spills across all 20 kernels (see ISA_AUDIT.md).
CXXFLAGS := -O3 --offload-arch=$(ARCH) -std=c++17 -DUSE_HIP -D__HIP_PLATFORM_AMD__ \
            -ffp-contract=off -fno-hip-fp32-correctly-rounded-divide-sqrt \
            -Wno-deprecated-pragma \
            -I. -I$(ROCM_LOCAL_INC) \
            -I$(OPENSPLAT_VENDOR)/tinyglm \
            -I$(OPENSPLAT_VENDOR)/nanoflann \
            -I$(OPENSPLAT_VENDOR) \
            -I/usr/include/opencv4

LDFLAGS := -lopencv_core -lopencv_imgcodecs -lopencv_imgproc

TARGET := hip_3dgs_v3

.PHONY: all clean

all: $(TARGET)

$(TARGET): hip_3dgs_v3.hip gsplat_gfx803.cuh colmap_io.hpp
	$(HIPCC) $(CXXFLAGS) hip_3dgs_v3.hip -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET) ply_to_spz
