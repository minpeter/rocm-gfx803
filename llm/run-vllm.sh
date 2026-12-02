#!/usr/bin/env bash
# Launch OpenAI-compatible vLLM (v0.29.0+gfx803) inside the ROCm 10.1 chroot on RX 570 (gfx803).
#
# Usage:
#   llm/run-vllm.sh <hf-model-or-local-path> [extra vllm serve args...]
#   MODEL=<hf-model-or-local-path> llm/run-vllm.sh [extra vllm serve args...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
readonly SCRIPT_DIR REPO_ROOT

usage() {
  cat <<EOF
Usage: $(basename "$0") <hf-model-or-path> [extra vllm serve args...]
       MODEL=<hf-model-or-path> $(basename "$0") [extra vllm serve args...]

Launch OpenAI-compatible vLLM (v0.29.0+gfx803) inside ../rocm/rocm10-chroot.

Environment variables (defaults tuned for RX 570 8GB):
  MODEL                       HF model repo ID or local path (or pass as first argument)
  ROCM10_CHROOT               Path to rocm10-chroot wrapper (default: ../rocm/rocm10-chroot; CHROOT_CMD also accepted)
  ROCM10_ROOT                 Override ROCm 10.1 rootfs path (default: \$HOME/rocm10/rootfs)
  HOST                        Bind host (default: 127.0.0.1)
  PORT                        Bind port (default: 8000)
  DTYPE                       Model dtype (default: float16)
  GPU_MEM_UTIL                vLLM --gpu-memory-utilization (default: 0.85)
  MAX_MODEL_LEN               vLLM --max-model-len (default: 4096)
  ENFORCE_EAGER               Set 1 to pass --enforce-eager, 0 to disable (default: 1)
  GPU_PINNED_MIN_XFER_SIZE    Linux 7.0 KFD H2D hang mitigation threshold (default: 4096)
  CHROOT_LD_PRELOAD           SGEMM shim inside chroot (default: /opt/rocm/lib/libgfx803_sgemm_shim.so; set empty to disable; preloaded only if present in ROCM10_ROOT)
  CHROOT_PYTHONPATH           PYTHONPATH inside chroot (default: /opt/rocm/share/amd_smi; host PYTHONPATH is not inherited)
  VLLM_USE_TRITON_FLASH_ATTN  Disable Triton flash attn on gfx803 (default: 0)
  HSA_OVERRIDE_GFX_VERSION    ROCm target override (default: 8.0.3)
  ROC_ENABLE_PRE_VEGA         Enable pre-Vega Polaris support (default: 1)
  TORCH_BLAS_PREFER_HIPBLASLT Disable hipBLASLt on Polaris (default: 0)
  HIP_VISIBLE_DEVICES         Optional GPU filter forwarded into chroot if set
  ROCR_VISIBLE_DEVICES        Optional ROCr GPU filter forwarded into chroot if set
EOF
}

if [ $# -gt 0 ]; then
  case "$1" in
    -h|--help) usage; exit 0 ;;
  esac
fi

MODEL="${MODEL:-}"
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
  MODEL="$1"
  shift
fi

if [ -z "$MODEL" ]; then
  echo "Error: Hugging Face model ID or local model path is required (pass as \$1 or set MODEL)." >&2
  echo "" >&2
  usage >&2
  exit 2
fi

CHROOT_CMD="${ROCM10_CHROOT:-${CHROOT_CMD:-$REPO_ROOT/rocm/rocm10-chroot}}"
if [ ! -x "$CHROOT_CMD" ]; then
  echo "Error: rocm10-chroot wrapper not found or not executable: $CHROOT_CMD" >&2
  echo "Set ROCM10_CHROOT (or CHROOT_CMD) or pull the ROCm 10.1 rootfs per rocm/README.md." >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-float16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"

export ROCM10_ROOT="${ROCM10_ROOT:-$HOME/rocm10/rootfs}"
export GPU_PINNED_MIN_XFER_SIZE="${GPU_PINNED_MIN_XFER_SIZE:-4096}"

CHROOT_LD_PRELOAD="${CHROOT_LD_PRELOAD-/opt/rocm/lib/libgfx803_sgemm_shim.so}"
CHROOT_PYTHONPATH="${CHROOT_PYTHONPATH:-/opt/rocm/share/amd_smi}"
VLLM_USE_TRITON_FLASH_ATTN="${VLLM_USE_TRITON_FLASH_ATTN:-0}"
HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-8.0.3}"
ROC_ENABLE_PRE_VEGA="${ROC_ENABLE_PRE_VEGA:-1}"
TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-0}"

env_args=(
  "ROCM_PATH=/opt/rocm"
  "PYTHONPATH=$CHROOT_PYTHONPATH"
  "GPU_PINNED_MIN_XFER_SIZE=$GPU_PINNED_MIN_XFER_SIZE"
  "VLLM_USE_TRITON_FLASH_ATTN=$VLLM_USE_TRITON_FLASH_ATTN"
  "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION"
  "ROC_ENABLE_PRE_VEGA=$ROC_ENABLE_PRE_VEGA"
  "TORCH_BLAS_PREFER_HIPBLASLT=$TORCH_BLAS_PREFER_HIPBLASLT"
)

if [ -n "$CHROOT_LD_PRELOAD" ]; then
  if [ -e "$ROCM10_ROOT$CHROOT_LD_PRELOAD" ] \
    || { [[ "$CHROOT_LD_PRELOAD" == /opt/rocm/lib/* ]] && compgen -G "$ROCM10_ROOT/opt/rocm/core-*/lib/${CHROOT_LD_PRELOAD#/opt/rocm/lib/}" >/dev/null; } \
    || sudo -n chroot "$ROCM10_ROOT" /usr/bin/test -e "$CHROOT_LD_PRELOAD" 2>/dev/null; then
    env_args=("LD_PRELOAD=$CHROOT_LD_PRELOAD" "${env_args[@]}")
  fi
fi

# Pass through optional Hugging Face cache/auth and ROCm GPU selection env vars if set by the caller.
for var in HF_HOME HF_HUB_CACHE HF_TOKEN HUGGING_FACE_HUB_TOKEN HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES; do
  if [ -n "${!var:-}" ]; then
    env_args+=("$var=${!var}")
  fi
done

vllm_args=(
  /opt/venv/bin/vllm serve "$MODEL"
  --host "$HOST"
  --port "$PORT"
  --dtype "$DTYPE"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
)

if [ "$ENFORCE_EAGER" = "1" ]; then
  vllm_args+=(--enforce-eager)
fi

exec "$CHROOT_CMD" env "${env_args[@]}" "${vllm_args[@]}" "$@"
