HIPCC ?= /opt/rocm/bin/hipcc
ROCM_PATH ?= /opt/rocm
FA_TARGET := ../libgfx803_flash_attn.so
W4A16_TARGET := ../libgfx803_w4a16.so
FUSED_TARGET := ../libgfx803_fused_ops.so
TARGETS := $(FA_TARGET) $(W4A16_TARGET) $(FUSED_TARGET)

CXXFLAGS := -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 -ffp-contract=off -I$(ROCM_PATH)/include
FUSED_CXXFLAGS := $(CXXFLAGS) -fno-hip-fp32-correctly-rounded-divide-sqrt
LDFLAGS  := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib

.PHONY: all clean audit

all: $(TARGETS)

$(FA_TARGET): flash_attn_gfx803.hip
	$(HIPCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(W4A16_TARGET): w4a16_gemv_gfx803.hip
	$(HIPCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(FUSED_TARGET): fused_ops_gfx803.hip
	$(HIPCC) $(FUSED_CXXFLAGS) $< -o $@ $(LDFLAGS)

audit: flash_attn_gfx803.hip w4a16_gemv_gfx803.hip fused_ops_gfx803.hip
	$(HIPCC) $(CXXFLAGS) -Rpass-analysis=kernel-resource-usage flash_attn_gfx803.hip -o $(FA_TARGET) $(LDFLAGS)
	$(HIPCC) $(CXXFLAGS) -Rpass-analysis=kernel-resource-usage w4a16_gemv_gfx803.hip -o $(W4A16_TARGET) $(LDFLAGS)
	$(HIPCC) $(FUSED_CXXFLAGS) -Rpass-analysis=kernel-resource-usage fused_ops_gfx803.hip -o $(FUSED_TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGETS)
