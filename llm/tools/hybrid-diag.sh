#!/usr/bin/env bash
# hybrid-diag.sh: Qwen3.6-35B-A3B Vulkan hybrid config sweep + per-op Vulkan perf log.
# Usage: hybrid-diag.sh [sweep|perflog|all]
# Env overrides:
#   LLAMA_BIN_DIR  Directory containing llama-bench (default: $HOME/src/llama.cpp/build-vulkan/bin)
#   M              Path to GGUF model (default: $HOME/models/Qwen3.6-35B-A3B-Q4_K_M.gguf)
#   OUT            Output log file path (default: unique file created via mktemp)
set -euo pipefail

B="${LLAMA_BIN_DIR:-$HOME/src/llama.cpp/build-vulkan/bin}"
M="${M:-$HOME/models/Qwen3.6-35B-A3B-Q4_K_M.gguf}"
MODE="${1:-all}"

case "$MODE" in
  -h|--help)
    echo "Usage: $(basename "$0") [sweep|perflog|all]"
    echo "Env: LLAMA_BIN_DIR=$B"
    echo "     M=$M"
    exit 0
    ;;
  sweep|perflog|all) ;;
  *)
    echo "Error: unknown mode '$MODE' (expected sweep, perflog, or all)" >&2
    exit 2
    ;;
esac

if [ ! -x "$B/llama-bench" ]; then
  echo "Error: llama-bench not found or not executable at $B/llama-bench" >&2
  echo "       Set LLAMA_BIN_DIR or build with llm/build-llama-vulkan.sh" >&2
  exit 1
fi

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/hybrid-diag.XXXXXX")"
trap 'rm -rf "$TMP_WORK"' EXIT
ERR_LOG="$TMP_WORK/hd-err.log"
PERF_LOG="$TMP_WORK/vk-perf.log"

if [ -z "${OUT:-}" ]; then
  OUT="$(mktemp "${TMPDIR:-/tmp}/hybrid-diag.$(date +%H%M%S).XXXXXX.log")"
fi

has_render_group() {
  case " $(id -Gn) " in
    *" render "*) return 0 ;;
    *) return 1 ;;
  esac
}

run_with_render() {
  if has_render_group; then
    "$@"
  else
    # POSIX /bin/sh-safe single-quote escaping for sg render -c
    local cmd="" arg sq="'" esc="'\\''"
    for arg in "$@"; do
      cmd+="'${arg//"$sq"/$esc}' "
    done
    sg render -c "$cmd"
  fi
}

run() { # run <label> [ENV=VAL ...] -- <llama-bench args>
  local L="$1"; shift
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    envs+=("$1")
    shift
  done
  if [ $# -eq 0 ]; then
    echo "Error: run() missing '--' separator for label '$L'" >&2
    return 1
  fi
  shift

  echo "### $L :: env[${envs[*]:-}] :: $*" | tee -a "$OUT"
  local cmd_args=()
  if [ "${#envs[@]}" -gt 0 ]; then
    cmd_args=(env "${envs[@]}")
  fi
  cmd_args+=("$B/llama-bench" -m "$M" -p 128 -n 64 -fa 1 -r 2 -o md "$@")

  : >"$ERR_LOG"
  (run_with_render "${cmd_args[@]}" 2>"$ERR_LOG" || true) \
    | grep -E "pp128|tg64" | sed 's/^/    /' | tee -a "$OUT" || true
  (grep -iE "out of memory|failed|error" "$ERR_LOG" || true) \
    | head -2 | sed 's/^/    ERR: /' | tee -a "$OUT"
}

if [ "$MODE" = sweep ] || [ "$MODE" = all ]; then
  run base-ncmoe40-t12            -- -ngl 99 -ncmoe 40 -t 12
  run gfxqueue-ncmoe40-t12        GGML_VK_ALLOW_GRAPHICS_QUEUE=1 -- -ngl 99 -ncmoe 40 -t 12
  run omp-passive-ncmoe40-t12     OMP_WAIT_POLICY=passive -- -ngl 99 -ncmoe 40 -t 12
  run ncmoe40-t8                  -- -ngl 99 -ncmoe 40 -t 8
  run ncmoe40-t6                  -- -ngl 99 -ncmoe 40 -t 6
  run ncmoe36-t12                 -- -ngl 99 -ncmoe 36 -t 12
  run ncmoe32-t12-nommap          -- -ngl 99 -ncmoe 32 -t 12 -mmp 0
  run ncmoe32-t4-nommap           -- -ngl 99 -ncmoe 32 -t 4 -mmp 0
  run ncmoe40-t12-nommap          -- -ngl 99 -ncmoe 40 -t 12 -mmp 0
  run cpu-only-t12                GGML_VK_VISIBLE_DEVICES=99 -- -ngl 0 -t 12
fi

if [ "$MODE" = perflog ] || [ "$MODE" = all ]; then
  echo "### perflog base-ncmoe40-t12 (per-op Vulkan timings)" | tee -a "$OUT"
  run_with_render env GGML_VK_PERF_LOGGER=1 \
    "$B/llama-bench" -m "$M" -p 0 -n 32 -fa 1 -r 1 -ngl 99 -ncmoe 40 -t 12 \
    >"$PERF_LOG" 2>&1 || true
  # summarise: top ops by total time
  python3 - "$PERF_LOG" <<'PY' | tee -a "$OUT"
import collections, re, sys
tot = collections.Counter()
cnt = collections.Counter()
with open(sys.argv[1], errors="ignore") as f:
    for line in f:
        m = re.search(r"^\s*(\S+)\s.*?(\d+(?:\.\d+)?)\s*us", line)
        # perf logger prints lines like: "MUL_MAT_ID(q4_K) ... 1234 us" after each graph
        if m and "us" in line:
            tot[m.group(1)] += float(m.group(2))
            cnt[m.group(1)] += 1
if not tot:
    print("    (no parsable perf lines)")
else:
    s = sum(tot.values())
    for k, v in tot.most_common(12):
        print("    %-40s %9.1f ms  %5.1f%%  n=%d" % (k, v / 1000, 100 * v / s, cnt[k]))
PY
fi
echo "log: $OUT"
