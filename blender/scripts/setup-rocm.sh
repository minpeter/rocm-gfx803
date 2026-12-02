#!/usr/bin/env bash
# Install the AMD ROCm 6.4.4 HIP runtime + compiler (no DKMS: the in-tree amdgpu/KFD of the Ubuntu kernel is used)
# on the GPU host (Ubuntu 24.04 llm-lab or Ubuntu 26.04 workstation). Idempotent.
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
# Ubuntu 26.04+ compatibility for ROCm 6.4.4 noble packages:
# - hipcc requires libstdc++-16-dev C++ headers on GCC 16 hosts.
# - rocm-llvm links against libxml2.so.2, whereas Ubuntu 26.04 ships libxml2.so.16.
if [ -e /usr/lib/x86_64-linux-gnu/libxml2.so.16 ]; then
  if apt-cache show libstdc++-16-dev >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q libstdc++-16-dev
  fi
  if [ -d "/opt/rocm-$VER/lib/llvm/lib" ] && [ ! -e "/opt/rocm-$VER/lib/llvm/lib/libxml2.so.2" ]; then
    sudo ln -sf /usr/lib/x86_64-linux-gnu/libxml2.so.16 "/opt/rocm-$VER/lib/llvm/lib/libxml2.so.2"
  fi
fi
sudo usermod -aG render,video "$USER"
/opt/rocm/bin/rocminfo | grep -E "Name: +gfx|Marketing Name" || true
