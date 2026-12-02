#!/usr/bin/env bash
# Build the CUDA extensions of the hard-tier models for HIP gfx803, inside the ROCm 7.14 rootfs:
#   scripts/rocm-chroot 7 bash scripts/build-hip-ext.sh
# torch.utils.cpp_extension hipifies the .cu sources itself on a ROCm torch, so the ports are build flags only:
#   diso               DiffDMC marching cubes (TripoSG flash decoder, Hunyuan3D 'dmc')
#   custom_rasterizer  Hunyuan3D-2.1 paint rasterizer (replaces nvdiffrast in 2.1)
#   mesh_inpaint_processor  Hunyuan3D-2.1 paint C++ (pybind11, CPU)
set -uo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$here/.venv7/bin:$PATH"  # cmake, ninja (pip wheels; the rootfs has none)
py="$here/.venv7/bin/python"
# FORCE_CUDA: diso only takes the CUDAExtension (hipified) path when it finds CUDA_HOME, which ROCm torch leaves unset.
export PYTORCH_ROCM_ARCH=gfx803 HIP_ARCHITECTURES=gfx803 MAX_JOBS=12 FORCE_CUDA=1
status=0
mkdir -p "$here/third_party/ext"
[ -d "$here/third_party/ext/diso" ] || git clone -q --recursive https://github.com/SarahWeiii/diso "$here/third_party/ext/diso"
uv pip install --python "$py" --no-build-isolation -v "$here/third_party/ext/diso" > "$here/logs/build-diso.log" 2>&1 \
  && echo "diso: OK" || { echo "diso: FAILED (logs/build-diso.log)"; status=1; }
uv pip install --python "$py" --no-build-isolation -v "$here/third_party/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer" \
  > "$here/logs/build-rasterizer.log" 2>&1 && echo "custom_rasterizer: OK" \
  || { echo "custom_rasterizer: FAILED (logs/build-rasterizer.log)"; status=1; }
( cd "$here/third_party/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer" && \
  read -r -a pybind_inc <<< "$("$py" -m pybind11 --includes)" && \
  c++ -O3 -Wall -shared -std=c++11 -fPIC "${pybind_inc[@]}" mesh_inpaint_processor.cpp \
  -o "mesh_inpaint_processor$("$py" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')" ) \
  > "$here/logs/build-inpaint.log" 2>&1 && echo "mesh_inpaint_processor: OK" \
  || { echo "mesh_inpaint_processor: FAILED (logs/build-inpaint.log)"; status=1; }
exit $status
