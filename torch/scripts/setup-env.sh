#!/usr/bin/env bash
# Build the Python env for the gfx803 model ports. Runs INSIDE the Schaka/rocm-gfx803 rootfs (ROCm 10.1 + torch 2.14
# built for gfx803), which ../../rocm/rocm10-chroot enters:
#   scripts/rocm-chroot 10 bash scripts/setup-env.sh            -> .venv   (ROCm 10.1: Idol, TripoSR)
#   scripts/rocm-chroot 7 bash scripts/setup-env.sh .venv7 hard  -> .venv7  (ROCm 7.14: also TripoSG, Hunyuan3D-2.1)
# The venv inherits the rootfs torch/torchvision (a .pth link to /opt/venv) and pins them with the rootfs constraints, so
# nothing replaces the gfx803 build with an official wheel (those dropped gfx803).
set -euo pipefail
here="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
venv="$here/${1:-.venv}"
[ -x "$venv/bin/python" ] || uv venv --python /opt/venv/bin/python "$venv"
# /opt/venv is itself a venv, so --system-site-packages would expose the base interpreter, not its torch.
echo /opt/venv/lib/python3.12/site-packages > "$venv/lib/python3.12/site-packages/rootfs-torch.pth"
uv pip install --python "$venv/bin/python" -c /opt/pip-constraints.txt \
  "diffusers>=0.36" plyfile tqdm omegaconf trimesh PyMCubes scikit-image open3d imageio xatlas \
  cloudpickle orjson packaging importlib_metadata pyvers
# tensordict pins the exact torch release it was built against; the rootfs torch is a git build uv cannot match.
uv pip install --python "$venv/bin/python" --no-deps "tensordict>=0.8"
uv pip install --python "$venv/bin/python" --no-deps -e "$here/third_party/idol-sdk"
if [ "${2:-}" = hard ]; then
  uv pip install --python "$venv/bin/python" -c /opt/pip-constraints.txt \
    transformers einops jaxtyping typeguard opencv-python-headless pymeshlab pygltflib ninja cmake pybind11 \
    psutil lightning-utilities safetensors addict lmdb yapf scipy future huggingface_hub
  # These declare a torch requirement uv cannot match against the rootfs git build (as with tensordict).
  uv pip install --python "$venv/bin/python" --no-deps peft accelerate pytorch-lightning timm torchmetrics basicsr realesrgan
fi
"$venv/bin/python" -c "import torch, diffusers, tensordict, mcubes, trimesh; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpu', torch.cuda.get_device_name(0))"
