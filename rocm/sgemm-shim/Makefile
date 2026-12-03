HIPCC ?= /opt/rocm/bin/hipcc
ROCM_PATH ?= /opt/rocm
TARGET := libgfx803_sgemm_shim.so

CXXFLAGS := -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 -I$(ROCM_PATH)/include
LDFLAGS  := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lrocblas -ldl

.PHONY: all clean

all: $(TARGET)

$(TARGET): gfx803_sgemm_shim.hip
	$(HIPCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)
