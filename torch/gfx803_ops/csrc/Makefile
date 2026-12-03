HIPCC ?= /opt/rocm/bin/hipcc
ROCM_PATH ?= /opt/rocm
TARGET := ../libgfx803_flash_attn.so

CXXFLAGS := -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 -ffp-contract=off -I$(ROCM_PATH)/include
LDFLAGS  := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib

.PHONY: all clean audit

all: $(TARGET)

$(TARGET): flash_attn_gfx803.hip
	$(HIPCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

audit: flash_attn_gfx803.hip
	$(HIPCC) $(CXXFLAGS) -Rpass-analysis=kernel-resource-usage $< -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)
