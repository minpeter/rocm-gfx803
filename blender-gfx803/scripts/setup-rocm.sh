#!/usr/bin/env bash
# Install the AMD ROCm 6.4.4 HIP runtime + compiler (no DKMS: the in-tree amdgpu/KFD of the Ubuntu kernel is used)
# on the GPU host (llm-lab, Ubuntu 24.04). Idempotent.
set -euo pipefail
VER=6.4.4
sudo install -d -m 0755 /etc/apt/keyrings
if [ ! -f /etc/apt/keyrings/rocm.gpg ]; then
  curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor | sudo tee /etc/apt/keyrings/rocm.gpg >/dev/null
fi
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/$VER noble main" |
  sudo tee /etc/apt/sources.list.d/rocm.list >/dev/null
# Prefer AMD's ROCm packages over any distro ones of the same name.
printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' | sudo tee /etc/apt/preferences.d/rocm-pin-600 >/dev/null
sudo apt-get update -q
# hip-runtime-amd: libamdhip64 (CLR) + ROCr; hipcc + rocm-llvm + rocm-device-libs: kernel compiler; rocminfo: check.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q hip-runtime-amd hipcc rocm-llvm rocm-device-libs rocminfo \
  rocm-smi-lib hip-dev
sudo usermod -aG render,video "$USER"
/opt/rocm/bin/rocminfo | grep -E "Name: +gfx|Marketing Name" || true
