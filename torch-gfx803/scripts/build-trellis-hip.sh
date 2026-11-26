#!/usr/bin/env bash
# Build trellis.cpp with ggml's HIP backend for gfx803 inside the ROCm 7.14 rootfs:
#   scripts/rocm-chroot 7 bash scripts/build-trellis-hip.sh       -> third_party/trellis.cpp/build-hip/trellis-cli
# TRELLIS_CMAKE_EXTRA=-DGGML_CUDA_FORCE_CUBLAS=ON BUILD_DIR=build-hip-blas: dequantise + rocBLAS instead of the
# q4 MMQ kernels (gfx803 has no dot4/MFMA instructions, so MMQ runs ~10x slower than the Vulkan backend).
# The published ROCm bundle targets TheRock ROCm 7 arches (gfx9+); gfx803 needs its own build.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$here/.venv7/bin:$PATH"  # cmake, ninja (pip wheels; the rootfs has none)
src="$here/third_party/trellis.cpp"
build="$src/${BUILD_DIR:-build-hip}"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx803 -DGPU_TARGETS=gfx803 -DCMAKE_HIP_ARCHITECTURES=gfx803 \
  -DTRELLIS_HIP_ARCH=gfx803 ${TRELLIS_CMAKE_EXTRA:-}
cmake --build "$build" --target trellis-cli -j "${JOBS:-12}"
