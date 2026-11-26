#!/usr/bin/env bash
# Rebuild Hunyuan3D-2.1's HIP extensions in .venv7 for the ROCm 10.1 rootfs's torch 2.14, inside that rootfs:
#   scripts/rocm-chroot 10 bash scripts/build-hunyuan-ext10.sh
#   custom_rasterizer  paint's triangle rasterizer, from its own source copy third_party/ext/custom_rasterizer10
#   diso               DiffDMC (shape with HUNYUAN_MC=dmc), from third_party/ext/diso10 (scripts/build-hip-ext10.sh's
#                      checkout, the .venv10 build for the same torch)
# .venv7's copies came from scripts/build-hip-ext.sh in the ROCm 7.14 rootfs (torch 2.13), which run_hunyuan.py no
# longer uses; they are kept in third_party/ext/<name>-rocm7-backup. Same flags as build-hip-ext10.sh. Compiles only;
# nothing here initialises HIP. mesh_inpaint_processor is plain C++ (no torch, no HIP) and needs no rebuild.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$here/.venv7/bin:$PATH"  # ninja, cmake (pip wheels; the rootfs has none)
py="$here/.venv7/bin/python"
site="$here/.venv7/lib/python3.12/site-packages"
export PYTORCH_ROCM_ARCH=gfx803 HIP_ARCHITECTURES=gfx803 MAX_JOBS=12 FORCE_CUDA=1
orig="$here/third_party/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer"
src="$here/third_party/ext/custom_rasterizer10"
if [ ! -d "$src" ]; then
  mkdir -p "$src/lib/custom_rasterizer_kernel"
  cp -r "$orig/setup.py" "$orig/custom_rasterizer" "$src/"
  for f in __init__.py rasterizer.h rasterizer.cpp grid_neighbor.cpp rasterizer_gpu.cu; do
    cp "$orig/lib/custom_rasterizer_kernel/$f" "$src/lib/custom_rasterizer_kernel/"
  done
fi
backup="$here/third_party/ext/custom_rasterizer-rocm7-backup"
if [ ! -d "$backup" ]; then
  mkdir -p "$backup"
  cp -a "$site"/custom_rasterizer_kernel*.so "$site/custom_rasterizer" "$site/custom_rasterizer-0.1.dist-info" "$backup/"
fi
backup="$here/third_party/ext/diso-rocm7-backup"
if [ ! -d "$backup" ]; then
  mkdir -p "$backup"
  cp -a "$site/diso" "$site/diso-0.1.4.dist-info" "$backup/"
fi
uv pip install --python "$py" --no-build-isolation -v "$src" > "$src/build-hip10.log" 2>&1 \
  && echo "custom_rasterizer: OK" || { echo "custom_rasterizer: FAILED ($src/build-hip10.log)"; exit 1; }
diso="$here/third_party/ext/diso10"
uv pip install --python "$py" --no-build-isolation -v "$diso" > "$diso/build-hip10-venv7.log" 2>&1 \
  && echo "diso: OK" || { echo "diso: FAILED ($diso/build-hip10-venv7.log)"; exit 1; }
