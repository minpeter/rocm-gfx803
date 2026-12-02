#!/bin/bash
# Start the Korean ASR API inside the ROCm 10.1 gfx803 rootfs.
# Host glibc cannot load that rootfs's libtorch, so the process runs via rocm10-chroot.
#
# Overridable environment variables:
#   APP_DIR / ASR_APP_DIR  Runtime state dir (token, server.pid, default models/, venv/)
#   VENV_DIR               Python virtualenv inside the ROCm chroot (default: $APP_DIR/venv)
#   SERVER_PY              Path to server.py (default: alongside this script)
#   ROCM10_CHROOT          Path to rocm10-chroot helper (default: <repo>/rocm/rocm10-chroot; CHROOT also accepted)
#   ROCM10_ROOT            Path to ROCm 10.1 rootfs (default: $HOME/rocm10/rootfs; ROOTFS also accepted)
#   ASR_TOKEN_FILE         Bearer token file (auto-generated with chmod 600 if missing/empty)
#   ASR_*                  Forwarded into the chroot (ASR_MODEL, ASR_BATCH_SIZE, ASR_PORT, ...)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

APP_DIR="${APP_DIR:-${ASR_APP_DIR:-$SCRIPT_DIR}}"
VENV_DIR="${VENV_DIR:-$APP_DIR/venv}"
SERVER_PY="${SERVER_PY:-$SCRIPT_DIR/server.py}"
CHROOT="${CHROOT:-${ROCM10_CHROOT:-$REPO_ROOT/rocm/rocm10-chroot}}"
ROOTFS="${ROOTFS:-${ROCM10_ROOT:-$HOME/rocm10/rootfs}}"
TOKEN_FILE="${ASR_TOKEN_FILE:-$APP_DIR/token}"

mkdir -p "$APP_DIR"
cd "$APP_DIR"
if [[ ! -s "$TOKEN_FILE" ]]; then
  umask 077
  openssl rand -hex 32 > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
fi
chmod 600 "$TOKEN_FILE"

# The sgemm shim corrects gfx803 fp32 GEMM. fp16 ASR still links rocBLAS.
# Inside the rootfs, /opt/rocm/lib is a chroot-absolute symlink (-> /etc/alternatives/rocm-lib -> /opt/rocm/core-*/lib),
# so also check $ROOTFS/opt/rocm/core-*/lib on the host to avoid losing the shim without NOPASSWD sudo.
PRELOAD=""
if [ -e "$ROOTFS/opt/rocm/lib/libgfx803_sgemm_shim.so" ] \
  || compgen -G "$ROOTFS/opt/rocm/core-*/lib/libgfx803_sgemm_shim.so" >/dev/null \
  || sudo -n chroot "$ROOTFS" /usr/bin/test -e /opt/rocm/lib/libgfx803_sgemm_shim.so 2>/dev/null; then
  PRELOAD="LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so"
fi

# rocm10-chroot uses `env -i`, so explicitly forward optional ASR_* overrides.
EXTRA_ENV=()
for var in ASR_MODEL ASR_MODEL_NAME ASR_HOST ASR_PORT ASR_BATCH_SIZE \
           ASR_MAX_UPLOAD_MB \
           ASR_CHUNK_TARGET_SEC ASR_CHUNK_TOL_SEC ASR_MIN_SUB_SEC \
           ASR_CHUNK_TIMEOUT_S ASR_KV_BUDGET_GIB ASR_TRIM_SILENCE; do
  if [[ -n "${!var:-}" ]]; then
    EXTRA_ENV+=("${var}=${!var}")
  fi
done

exec env ROCM10_ROOT="$ROOTFS" "$CHROOT" \
  env \
    ASR_APP_DIR="$APP_DIR" \
    ASR_TOKEN_FILE="$TOKEN_FILE" \
    HSA_OVERRIDE_GFX_VERSION=8.0.3 \
    ROC_ENABLE_PRE_VEGA=1 \
    TORCH_BLAS_PREFER_HIPBLASLT=0 \
    ROCM_PATH=/opt/rocm \
    PYTHONPATH=/opt/rocm/lib \
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
    TOKENIZERS_PARALLELISM=false \
    ${PRELOAD:+"$PRELOAD"} \
    ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
    PATH="$VENV_DIR/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin" \
    "$VENV_DIR/bin/python" -u "$SERVER_PY"
