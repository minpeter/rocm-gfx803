#!/usr/bin/env bash
# Build diso (DiffDMC, the TripoSG flash decoder's marching cubes) for HIP gfx803 into .venv10, inside the ROCm 10.1
# rootfs:
#   scripts/rocm-chroot 10 bash scripts/build-hip-ext10.sh
# Same flags as scripts/build-hip-ext.sh (the ROCm 7.14 build), from its own source copy third_party/ext/diso10 so the
# hipified sources and build/ of the .venv7 build are left alone. Compiles only; nothing here initialises HIP.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$here/.venv10/bin:$PATH"  # cmake, ninja (pip wheels; the rootfs has none)
py="$here/.venv10/bin/python"
# FORCE_CUDA: diso only takes the CUDAExtension (hipified) path when it finds CUDA_HOME, which ROCm torch leaves unset.
export PYTORCH_ROCM_ARCH=gfx803 HIP_ARCHITECTURES=gfx803 MAX_JOBS=12 FORCE_CUDA=1
src="$here/third_party/ext/diso10"
if [ ! -d "$src" ]; then
  git clone -q --recursive https://github.com/SarahWeiii/diso "$src"
  git -C "$src" checkout -q 9792ad9  # the commit of the ROCm 7.14 build (third_party/ext/diso)
fi
uv pip install --python "$py" --no-build-isolation -v "$src" > "$src/build-hip10.log" 2>&1 \
  && echo "diso: OK" || { echo "diso: FAILED ($src/build-hip10.log)"; exit 1; }
