HIPCC ?= /opt/rocm/bin/hipcc
ROCM_PATH ?= /opt/rocm
FA_TARGET := ../libgfx803_flash_attn.so
W4A16_TARGET := ../libgfx803_w4a16.so
TARGETS := $(FA_TARGET) $(W4A16_TARGET)

CXXFLAGS := -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 -ffp-contract=off -I$(ROCM_PATH)/include
LDFLAGS  := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib

.PHONY: all clean audit

all: $(TARGETS)

$(FA_TARGET): flash_attn_gfx803.hip
	$(HIPCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(W4A16_TARGET): w4a16_gemv_gfx803.hip
	$(HIPCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

audit: flash_attn_gfx803.hip w4a16_gemv_gfx803.hip
	$(HIPCC) $(CXXFLAGS) -Rpass-analysis=kernel-resource-usage flash_attn_gfx803.hip -o $(FA_TARGET) $(LDFLAGS)
	$(HIPCC) $(CXXFLAGS) -Rpass-analysis=kernel-resource-usage w4a16_gemv_gfx803.hip -o $(W4A16_TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGETS)
