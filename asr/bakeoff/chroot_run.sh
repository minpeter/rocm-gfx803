#!/bin/bash
# Run a command inside the ROCm 10.1 gfx803 chroot with bakeoff env (online HF).
#
# Usage:
#   chroot_run.sh [EXTRA_ENV=...]... -- cmd args...
#
# Overridable environment variables:
#   APP_DIR / VENV_DIR  ASR venv location (default: <repo>/asr/server/venv)
#   ROCM10_ROOT         ROCm 10.1 rootfs (default: $HOME/rocm10/rootfs; ROOTFS also accepted)
#   ROCM10_CHROOT       rocm10-chroot wrapper (default: <repo>/rocm/rocm10-chroot; CHROOT also accepted)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

APP_DIR="${APP_DIR:-$SCRIPT_DIR/../server}"
VENV_DIR="${VENV_DIR:-$APP_DIR/venv}"
ROOTFS="${ROOTFS:-${ROCM10_ROOT:-$HOME/rocm10/rootfs}}"
CHROOT="${CHROOT:-${ROCM10_CHROOT:-$REPO_ROOT/rocm/rocm10-chroot}}"

EXTRA=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  EXTRA+=("$1")
  shift
done
if [[ $# -gt 0 && "$1" == "--" ]]; then
  shift
fi

PRELOAD=""
if [ -e "$ROOTFS/opt/rocm/lib/libgfx803_sgemm_shim.so" ] \
  || compgen -G "$ROOTFS/opt/rocm/core-*/lib/libgfx803_sgemm_shim.so" >/dev/null \
  || sudo -n chroot "$ROOTFS" /usr/bin/test -e /opt/rocm/lib/libgfx803_sgemm_shim.so 2>/dev/null; then
  PRELOAD="LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so"
fi

exec env ROCM10_ROOT="$ROOTFS" "$CHROOT" \
  env \
    HSA_OVERRIDE_GFX_VERSION=8.0.3 \
    ROC_ENABLE_PRE_VEGA=1 \
    TORCH_BLAS_PREFER_HIPBLASLT=0 \
    ROCM_PATH=/opt/rocm \
    PYTHONPATH=/opt/rocm/lib \
    TOKENIZERS_PARALLELISM=false \
    ${PRELOAD:+"$PRELOAD"} \
    PATH="$VENV_DIR/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin" \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    "$@"
