#!/usr/bin/env bash
# Reproducible llama-bench wrapper comparing Mesa RADV Vulkan RX 570 vs CPU baseline (pp512 / tg128).
#
# Usage:
#   llm/bench-llm.sh [--gpu-only] <model.gguf> [extra llama-bench args...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
readonly SCRIPT_DIR

usage() {
  cat <<EOF
Usage: $(basename "$0") [--gpu-only] <model.gguf> [extra llama-bench args...]
       MODEL=<model.gguf> $(basename "$0") [--gpu-only] [extra llama-bench args...]

Benchmark a GGUF model with llama-bench on pp512/tg128 comparing:
  - Vulkan RX 570 (-ngl 99 -fa 1)
  - CPU baseline  (-ngl 0  -fa 1)  (skipped with --gpu-only)

Options:
  --gpu-only   Run only the Vulkan RX 570 benchmark (skip CPU baseline)
  -h, --help   Show this help message

Environment variables:
  MODEL                    Path to GGUF model file (or pass as positional arg)
  LLAMA_BENCH              Path to llama-bench binary (auto-detected if unset)
  PROMPT_TOKENS            Prompt eval token count -p (default: 512)
  GEN_TOKENS               Token generation count -n (default: 128)
  REPS                     Repetitions -r (default: 3)
  THREADS                  CPU threads -t (default: 8)
  NGL                      GPU layers for Vulkan run (default: 99)
  GGML_VK_VISIBLE_DEVICES  Vulkan device index/list (default: 0)
  OUTPUT_FORMAT            llama-bench -o format (default: md)
EOF
}

GPU_ONLY=0
MODEL="${MODEL:-}"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu-only)
      GPU_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    -*)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    *)
      if [ -z "$MODEL" ]; then
        MODEL="$1"
      else
        EXTRA_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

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

LLAMA_BENCH="${LLAMA_BENCH:-}"
if [ -z "$LLAMA_BENCH" ]; then
  if [ -x "$HOME/src/llama.cpp/build-vulkan/bin/llama-bench" ]; then
    LLAMA_BENCH="$HOME/src/llama.cpp/build-vulkan/bin/llama-bench"
  elif command -v llama-bench >/dev/null 2>&1; then
    LLAMA_BENCH="$(command -v llama-bench)"
  else
    echo "Error: llama-bench binary not found." >&2
    echo "Build it first with: $SCRIPT_DIR/build-llama-vulkan.sh" >&2
    echo "Or set LLAMA_BENCH=/path/to/llama-bench." >&2
    exit 1
  fi
elif [ ! -x "$LLAMA_BENCH" ]; then
  echo "Error: LLAMA_BENCH is not executable: $LLAMA_BENCH" >&2
  exit 1
fi

PROMPT_TOKENS="${PROMPT_TOKENS:-512}"
GEN_TOKENS="${GEN_TOKENS:-128}"
REPS="${REPS:-3}"
THREADS="${THREADS:-8}"
NGL="${NGL:-99}"
OUTPUT_FORMAT="${OUTPUT_FORMAT:-md}"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-0}"

common_args=(
  -m "$MODEL"
  -p "$PROMPT_TOKENS"
  -n "$GEN_TOKENS"
  -r "$REPS"
  -t "$THREADS"
  -o "$OUTPUT_FORMAT"
)

echo "==> Model: $MODEL (pp${PROMPT_TOKENS} / tg${GEN_TOKENS}, reps=${REPS}, threads=${THREADS})"
echo "==> [1/2] Vulkan RX 570 (-ngl $NGL -fa 1, GGML_VK_VISIBLE_DEVICES=$GGML_VK_VISIBLE_DEVICES)"
"$LLAMA_BENCH" "${common_args[@]}" -ngl "$NGL" -fa 1 "${EXTRA_ARGS[@]}"

if [ "$GPU_ONLY" -eq 0 ]; then
  echo ""
  echo "==> [2/2] CPU baseline (-ngl 0 -fa 1)"
  "$LLAMA_BENCH" "${common_args[@]}" -ngl 0 -fa 1 "${EXTRA_ARGS[@]}"
fi
