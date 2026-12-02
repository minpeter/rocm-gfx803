#!/usr/bin/env bash
# Launch OpenAI-compatible llama-server accelerated on AMD Radeon RX 570 via Mesa RADV Vulkan.
#
# Usage:
#   llm/run-llama-vulkan.sh /path/to/model.gguf [extra llama-server args...]
#   MODEL=/path/to/model.gguf llm/run-llama-vulkan.sh [extra llama-server args...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
readonly SCRIPT_DIR

usage() {
  cat <<EOF
Usage: $(basename "$0") <model.gguf> [extra llama-server args...]
       MODEL=<model.gguf> $(basename "$0") [extra llama-server args...]

Launch OpenAI-compatible llama-server on RX 570 8GB via Mesa RADV Vulkan.

Environment variables (defaults tuned for RX 570 8GB):
  MODEL                    Path to GGUF model file (or pass as first argument)
  LLAMA_SERVER             Path to llama-server binary (auto-detected if unset)
  HOST                     Bind host (default: 127.0.0.1)
  PORT                     Bind port (default: 8080)
  NGL                      GPU layers to offload (default: 99)
  CTX_SIZE                 Context size (default: 8192)
  THREADS                  CPU threads (default: 8)
  FLASH_ATTN               Flash attention mode: on|off|auto (default: on)
  GGML_VK_VISIBLE_DEVICES  Vulkan device index/list (default: 0)
  ALIAS                    Optional model alias exposed by OpenAI API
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
  echo "Error: GGUF model path is required (pass as \$1 or set MODEL)." >&2
  echo "" >&2
  usage >&2
  exit 2
fi

if [ ! -f "$MODEL" ]; then
  echo "Error: model file not found: $MODEL" >&2
  echo "" >&2
  usage >&2
  exit 2
fi

LLAMA_SERVER="${LLAMA_SERVER:-}"
if [ -z "$LLAMA_SERVER" ]; then
  if [ -x "$HOME/src/llama.cpp/build-vulkan/bin/llama-server" ]; then
    LLAMA_SERVER="$HOME/src/llama.cpp/build-vulkan/bin/llama-server"
  elif command -v llama-server >/dev/null 2>&1; then
    LLAMA_SERVER="$(command -v llama-server)"
  else
    echo "Error: llama-server binary not found." >&2
    echo "Build it first with: $SCRIPT_DIR/build-llama-vulkan.sh" >&2
    echo "Or set LLAMA_SERVER=/path/to/llama-server." >&2
    exit 1
  fi
elif [ ! -x "$LLAMA_SERVER" ]; then
  echo "Error: LLAMA_SERVER is not executable: $LLAMA_SERVER" >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
NGL="${NGL:-99}"
CTX_SIZE="${CTX_SIZE:-8192}"
THREADS="${THREADS:-8}"
FLASH_ATTN="${FLASH_ATTN:-on}"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-0}"
ALIAS="${ALIAS:-}"

args=(
  -m "$MODEL"
  --host "$HOST"
  --port "$PORT"
  -ngl "$NGL"
  -c "$CTX_SIZE"
  -t "$THREADS"
  -fa "$FLASH_ATTN"
  --jinja
)

if [ -n "$ALIAS" ]; then
  args+=(--alias "$ALIAS")
fi

exec "$LLAMA_SERVER" "${args[@]}" "$@"
