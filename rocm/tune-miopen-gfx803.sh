#!/usr/bin/env bash
# MIOpen FindDB audit & persistent user-DB warmup/tuning helper for AMD Polaris (gfx803).
#
# Upstream ROCm 10.1 dropped prebuilt gfx803 system FindDB files from share/miopen/db/,
# causing MIOpen to emit:
#   MIOpen: Warning [ParseAndLoadDb] File is unreadable: ".../miopen/db/gfx803_32.HIP.fdb.txt"
# and re-search convolution algorithms on cold runs.
#
# This script:
#   1. Audits rootfs/host system MIOpen DBs, KFD CU count, user .ufdb.txt/.ukdb caches,
#      and GPU DPM performance level (--check, safe dry-run with zero GPU compute).
#   2. Optionally seeds a persistent user DB from a discovered or user-supplied
#      gfx803_*.HIP.fdb.txt (e.g., an older ROCm gfx803_36.HIP.fdb.txt mapped to 32 CU).
#   3. Runs a targeted PyTorch Conv2d + ConvTranspose2d warmup pass under
#      MIOPEN_FIND_MODE=NORMAL + MIOPEN_FIND_ENFORCE=DB_UPDATE (or SEARCH_DB_UPDATE
#      with --exhaustive) to populate $MIOPEN_USER_DB_PATH and $MIOPEN_CUSTOM_CACHE_DIR
#      across common ResNet / UNet / Stable Diffusion shapes (FP16 & FP32).
#
# Usage:
#   rocm/tune-miopen-gfx803.sh [options]
#
# Options:
#   --check          Dry-run audit of MIOpen DB files, caches, and env (no GPU compute)
#   --apply          Populate persistent user MIOpen DB on GPU (default)
#   --quick          Tune a compact subset of shapes for fast smoke-warmup
#   --exhaustive     Use SEARCH_DB_UPDATE (deep 9D kernel search; slower)
#   --dtypes LIST    Comma-separated dtypes: fp16,fp32 (default: fp16,fp32)
#   --cu N           Override detected CU count (default: auto from KFD, fallback 32)
#   --rootfs PATH    ROCm 10.1 rootfs path (default: ${ROCM10_ROOT:-$HOME/rocm10/rootfs})
#   --seed-db FILE   Optional gfx803_*.HIP.fdb.txt to import into MIOPEN_USER_DB_PATH
#   -h, --help       Show this help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ROCM10_ROOT="${ROCM10_ROOT:-$HOME/rocm10/rootfs}"
MIOPEN_USER_DB_PATH="${MIOPEN_USER_DB_PATH:-$HOME/.config/miopen}"
MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_CUSTOM_CACHE_DIR:-$HOME/.cache/miopen}"
MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-NORMAL}"
MIOPEN_FIND_ENFORCE="${MIOPEN_FIND_ENFORCE:-DB_UPDATE}"

MODE="apply"
QUICK=0
DTYPES="fp16,fp32"
CU_OVERRIDE=""
SEED_DB=""

usage() {
  sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --check)
      MODE="check"
      shift
      ;;
    --apply)
      MODE="apply"
      shift
      ;;
    --quick)
      QUICK=1
      shift
      ;;
    --exhaustive)
      MIOPEN_FIND_ENFORCE="SEARCH_DB_UPDATE"
      shift
      ;;
    --dtypes)
      [ $# -ge 2 ] || { echo "Error: --dtypes requires a value (e.g. fp16,fp32)" >&2; exit 2; }
      DTYPES="$2"
      shift 2
      ;;
    --dtypes=*)
      DTYPES="${1#--dtypes=}"
      shift
      ;;
    --cu)
      [ $# -ge 2 ] || { echo "Error: --cu requires an integer (e.g. 32 or 36)" >&2; exit 2; }
      CU_OVERRIDE="$2"
      shift 2
      ;;
    --cu=*)
      CU_OVERRIDE="${1#--cu=}"
      shift
      ;;
    --rootfs)
      [ $# -ge 2 ] || { echo "Error: --rootfs requires a directory path" >&2; exit 2; }
      ROCM10_ROOT="$2"
      shift 2
      ;;
    --rootfs=*)
      ROCM10_ROOT="${1#--rootfs=}"
      shift
      ;;
    --seed-db)
      [ $# -ge 2 ] || { echo "Error: --seed-db requires a file path" >&2; exit 2; }
      SEED_DB="$2"
      shift 2
      ;;
    --seed-db=*)
      SEED_DB="${1#--seed-db=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      echo "Run '${BASH_SOURCE[0]} --help' for usage." >&2
      exit 2
      ;;
  esac
done

detect_polaris_cu() {
  if [ -n "$CU_OVERRIDE" ]; then
    printf '%s' "$CU_OVERRIDE"
    return
  fi

  local prop simds per_cu target
  for prop in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$prop" ] || continue
    simds="$(awk '$1 == "simd_count" { print $2; exit }' "$prop" 2>/dev/null || true)"
    per_cu="$(awk '$1 == "simd_per_cu" { print $2; exit }' "$prop" 2>/dev/null || true)"
    target="$(awk '$1 == "gfx_target_version" { print $2; exit }' "$prop" 2>/dev/null || true)"
    if [ "${simds:-0}" -gt 0 ] 2>/dev/null; then
      if [ "${target:-0}" -eq 80003 ] || [ "${target:-0}" -eq 80300 ]; then
        if [ "${per_cu:-0}" -gt 0 ] 2>/dev/null; then
          printf '%s' "$((simds / per_cu))"
          return
        fi
        printf '%s' "$((simds / 4))"
        return
      fi
    fi
  done

  printf '32'
}

format_bytes() {
  local bytes="$1"
  if [ "$bytes" -ge 1048576 ]; then
    awk -v b="$bytes" 'BEGIN { printf "%.2f MiB", b / 1048576 }'
  elif [ "$bytes" -ge 1024 ]; then
    awk -v b="$bytes" 'BEGIN { printf "%.1f KiB", b / 1024 }'
  else
    printf '%s B' "$bytes"
  fi
}

discover_system_miopen_dirs() {
  local candidates=()
  local d real seen=""

  # Rootfs MIOpen DB paths
  for d in \
    "$ROCM10_ROOT"/opt/rocm/core-*/share/miopen/db \
    "$ROCM10_ROOT/opt/rocm/share/miopen/db"; do
    [ -d "$d" ] && candidates+=("$d")
  done

  # Host or in-container /opt/rocm* paths
  for d in \
    /opt/rocm/core-*/share/miopen/db \
    /opt/rocm/share/miopen/db \
    /opt/rocm-*/share/miopen/db; do
    [ -d "$d" ] && candidates+=("$d")
  done

  for d in "${candidates[@]}"; do
    real="$(readlink -f "$d" 2>/dev/null || printf '%s' "$d")"
    case ":$seen:" in
      *":$real:"*) continue ;;
      *) seen="${seen:+$seen:}$real"; printf '%s\n' "$real" ;;
    esac
  done
}

find_system_gfx803_dbs() {
  local dir f
  while IFS= read -r dir; do
    [ -n "$dir" ] || continue
    for f in "$dir"/gfx803*; do
      [ -e "$f" ] && printf '%s\n' "$f"
    done
  done < <(discover_system_miopen_dirs)
}

count_user_db_entries() {
  local total=0 f lines
  if [ -d "$MIOPEN_USER_DB_PATH" ]; then
    for f in "$MIOPEN_USER_DB_PATH"/gfx803*.ufdb.txt "$MIOPEN_USER_DB_PATH"/gfx803*.fdb.txt; do
      [ -f "$f" ] || continue
      lines="$(wc -l < "$f" 2>/dev/null || printf '0')"
      total=$((total + lines))
    done
  fi
  printf '%s' "$total"
}

audit_miopen_env() {
  local cu="$1"
  local expected_sys_db="gfx803_${cu}.HIP.fdb.txt"
  local dir count f size lines
  local found_sys_dirs=0
  local found_sys_gfx803=0
  local found_user_db=0
  local found_cache_db=0

  echo "=== MIOpen gfx803 FindDB & Cache Audit ==="
  echo "Target GPU              : gfx803 (${cu} CUs -> expects ${expected_sys_db})"
  echo "ROCm 10.1 rootfs        : ${ROCM10_ROOT} ($([ -d "$ROCM10_ROOT/opt/rocm" ] && echo "present" || echo "not found"))"
  echo "MIOPEN_USER_DB_PATH     : ${MIOPEN_USER_DB_PATH}"
  echo "MIOPEN_CUSTOM_CACHE_DIR : ${MIOPEN_CUSTOM_CACHE_DIR}"
  echo "MIOPEN_FIND_MODE        : ${MIOPEN_FIND_MODE}"
  echo "MIOPEN_FIND_ENFORCE     : ${MIOPEN_FIND_ENFORCE}"
  echo ""

  echo "--- System MIOpen DB directories ---"
  while IFS= read -r dir; do
    [ -n "$dir" ] || continue
    found_sys_dirs=$((found_sys_dirs + 1))
    count="$(find "$dir" -maxdepth 1 -type f 2>/dev/null | wc -l)"
    echo "  [DIR]  ${dir} (${count} files total)"
    for f in "$dir"/gfx803*; do
      [ -e "$f" ] || continue
      found_sys_gfx803=$((found_sys_gfx803 + 1))
      size="$(stat -c%s "$f" 2>/dev/null || printf '0')"
      echo "         + $(basename "$f") ($(format_bytes "$size"))"
    done
  done < <(discover_system_miopen_dirs)

  if [ "$found_sys_dirs" -eq 0 ]; then
    echo "  [INFO] No system share/miopen/db directories found on host or rootfs."
  elif [ "$found_sys_gfx803" -eq 0 ]; then
    echo "  [INFO] 0 gfx803* system FindDB files found (neither gfx803_32.HIP.fdb.txt nor gfx803_36.HIP.fdb.txt)."
    echo "         Upstream ROCm 10.1 dropped prebuilt gfx803 FindDBs; persistent user DB (.ufdb.txt) is required."
  fi
  echo ""

  echo "--- Persistent User MIOpen DB (${MIOPEN_USER_DB_PATH}) ---"
  if [ -d "$MIOPEN_USER_DB_PATH" ]; then
    for f in "$MIOPEN_USER_DB_PATH"/gfx803*.ufdb.txt "$MIOPEN_USER_DB_PATH"/gfx803*.fdb.txt; do
      [ -f "$f" ] || continue
      found_user_db=$((found_user_db + 1))
      size="$(stat -c%s "$f" 2>/dev/null || printf '0')"
      lines="$(wc -l < "$f" 2>/dev/null || printf '0')"
      echo "  [PASS] $(basename "$f"): ${lines} tuned entries ($(format_bytes "$size"))"
    done
    if [ "$found_user_db" -eq 0 ]; then
      echo "  [WARN] Directory exists, but no gfx803*.ufdb.txt / gfx803*.fdb.txt found yet."
    fi
  else
    echo "  [WARN] Directory does not exist yet (will be created on --apply)."
  fi
  echo ""

  echo "--- Compiled User Kernel Cache (${MIOPEN_CUSTOM_CACHE_DIR}) ---"
  if [ -d "$MIOPEN_CUSTOM_CACHE_DIR" ]; then
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      found_cache_db=$((found_cache_db + 1))
      size="$(stat -c%s "$f" 2>/dev/null || printf '0')"
      echo "  [PASS] ${f#"$MIOPEN_CUSTOM_CACHE_DIR"/} ($(format_bytes "$size"))"
    done < <(find "$MIOPEN_CUSTOM_CACHE_DIR" -type f -name 'gfx803*.ukdb' 2>/dev/null | sort)
    if [ "$found_cache_db" -eq 0 ]; then
      echo "  [WARN] Directory exists, but no gfx803*.ukdb compiled kernel cache found yet."
    fi
  else
    echo "  [WARN] Directory does not exist yet (will be created on --apply)."
  fi
  echo ""

  echo "--- GPU DPM Performance Profile (read-only) ---"
  local card dev vendor level sclk_line mclk_line any_card=0
  for card in /sys/class/drm/card[0-9]*; do
    case "$(basename "$card")" in
      *-*) continue ;;
    esac
    dev="$card/device"
    [ -r "$dev/vendor" ] || continue
    vendor="$(cat "$dev/vendor" 2>/dev/null || true)"
    [ "$vendor" = "0x1002" ] || continue
    any_card=1
    level="$(cat "$dev/power_dpm_force_performance_level" 2>/dev/null || echo "unknown")"
    sclk_line="$(awk '/\*/ { printf "%s", $2 }' "$dev/pp_dpm_sclk" 2>/dev/null || echo "?")"
    mclk_line="$(awk '/\*/ { printf "%s", $2 }' "$dev/pp_dpm_mclk" 2>/dev/null || echo "?")"
    echo "  [INFO] $(basename "$card"): power_dpm_force_performance_level=${level} (active SCLK=${sclk_line}, MCLK=${mclk_line})"
    if [ "$level" != "high" ]; then
      echo "         Tip: run 'sudo gfx803 perf high' before --apply for consistent tuning timings."
    fi
  done
  if [ "$any_card" -eq 0 ]; then
    echo "  [INFO] No AMD (0x1002) DRM card detected under /sys/class/drm/."
  fi
  echo ""

  echo "--- Recommended Persistent MIOpen Environment ---"
  echo "  export MIOPEN_USER_DB_PATH=\"${MIOPEN_USER_DB_PATH}\""
  echo "  export MIOPEN_CUSTOM_CACHE_DIR=\"${MIOPEN_CUSTOM_CACHE_DIR}\""
  echo "  export MIOPEN_DISABLE_CACHE=0"
  if [ "$found_user_db" -eq 0 ]; then
    echo "  # Run tuning pass once to populate the user DB:"
    echo "  bash rocm/tune-miopen-gfx803.sh --apply"
  fi
}

seed_user_finddb() {
  local cu="$1"
  local source_db="$SEED_DB"
  local target_db="${MIOPEN_USER_DB_PATH}/gfx803_${cu}.HIP.fdb.txt"

  if [ -z "$source_db" ]; then
    local candidate
    while IFS= read -r candidate; do
      [ -n "$candidate" ] || continue
      case "$(basename "$candidate")" in
        "gfx803_${cu}.HIP.fdb.txt")
          source_db="$candidate"
          break
          ;;
        gfx803_36.HIP.fdb.txt|gfx803_32.HIP.fdb.txt)
          [ -z "$source_db" ] && source_db="$candidate"
          ;;
      esac
    done < <(find_system_gfx803_dbs)
  fi

  if [ -n "$source_db" ]; then
    if [ ! -r "$source_db" ]; then
      echo "Error: --seed-db file is not readable: $source_db" >&2
      exit 1
    fi
    if [ ! -f "$target_db" ]; then
      cp "$source_db" "$target_db"
      echo "[SEED] Copied $(basename "$source_db") -> ${target_db}"
    else
      echo "[SEED] Keeping existing ${target_db}"
    fi
  fi
}

run_tuning_pass() {
  local cu="$1"
  local before_entries after_entries

  mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
  seed_user_finddb "$cu"
  before_entries="$(count_user_db_entries)"

  echo "=== Running MIOpen gfx803 (${cu} CU) Warmup & Tuning Pass ==="
  echo "MIOPEN_USER_DB_PATH     : ${MIOPEN_USER_DB_PATH}"
  echo "MIOPEN_CUSTOM_CACHE_DIR : ${MIOPEN_CUSTOM_CACHE_DIR}"
  echo "MIOPEN_FIND_MODE        : ${MIOPEN_FIND_MODE}"
  echo "MIOPEN_FIND_ENFORCE     : ${MIOPEN_FIND_ENFORCE}"
  echo "Dtypes / Quick          : ${DTYPES} / quick=${QUICK}"
  echo "Entries before tuning   : ${before_entries}"
  echo ""

  local py_script
  py_script="$(cat <<'PYEOF'
import os
import sys
import time
import torch
import torch.nn as nn

dtypes_arg = os.environ.get("GFX803_TUNE_DTYPES", "fp16,fp32")
quick = os.environ.get("GFX803_TUNE_QUICK", "0") == "1"

dtype_map = {"fp16": torch.float16, "fp32": torch.float32}
dtypes = []
for tok in dtypes_arg.split(","):
    tok = tok.strip().lower()
    if tok in dtype_map:
        dtypes.append((tok, dtype_map[tok]))
if not dtypes:
    raise SystemExit(f"Unsupported --dtypes value: {dtypes_arg}")

assert torch.cuda.is_available(), "CUDA/ROCm GPU not available"
dev = torch.device("cuda:0")
print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | HIP {torch.version.hip}")

# (op, batch, c_in, c_out, h, w, kernel, stride, padding, label)
if quick:
    shapes = [
        ("conv2d", 1, 3, 64, 224, 224, 3, 2, 1, "resnet-stem-3x3"),
        ("conv2d", 16, 64, 64, 56, 56, 3, 1, 1, "resnet-64"),
        ("conv2d", 2, 320, 320, 64, 64, 3, 1, 1, "sd-unet-320"),
        ("conv2d", 2, 320, 640, 32, 32, 3, 1, 1, "sd-unet-640"),
        ("convT2d", 2, 128, 64, 32, 32, 4, 2, 1, "unet-up-4x4"),
        ("convT2d", 1, 64, 32, 64, 64, 4, 2, 1, "unet-up-64-4x4"),
    ]
else:
    shapes = [
        # ResNet-style Conv2d (B=1, 16)
        ("conv2d", 1, 3, 64, 224, 224, 3, 2, 1, "resnet-stem-b1"),
        ("conv2d", 16, 3, 64, 224, 224, 3, 2, 1, "resnet-stem-b16"),
        ("conv2d", 1, 64, 64, 56, 56, 3, 1, 1, "resnet-64-b1"),
        ("conv2d", 16, 64, 64, 56, 56, 3, 1, 1, "resnet-64-b16"),
        ("conv2d", 16, 64, 128, 56, 56, 3, 2, 1, "resnet-64to128-b16"),
        ("conv2d", 16, 128, 128, 28, 28, 3, 1, 1, "resnet-128-b16"),
        # UNet / VAE Conv2d (B=1, 2)
        ("conv2d", 1, 3, 32, 128, 128, 3, 1, 1, "unet-in-b1"),
        ("conv2d", 2, 3, 32, 128, 128, 3, 1, 1, "unet-in-b2"),
        ("conv2d", 2, 32, 64, 128, 128, 3, 2, 1, "unet-32to64-b2"),
        ("conv2d", 2, 64, 128, 64, 64, 3, 2, 1, "unet-64to128-b2"),
        ("conv2d", 1, 128, 128, 32, 32, 3, 1, 1, "unet-128-b1"),
        ("conv2d", 2, 128, 128, 32, 32, 3, 1, 1, "unet-128-b2"),
        # Stable Diffusion 1.5 UNet Conv2d (latent 64/32/16, ch 320/640, B=1, 2)
        ("conv2d", 1, 3, 320, 64, 64, 3, 1, 1, "sd-in-3to320-b1"),
        ("conv2d", 2, 320, 320, 64, 64, 3, 1, 1, "sd-320-64-b2"),
        ("conv2d", 1, 320, 320, 64, 64, 3, 1, 1, "sd-320-64-b1"),
        ("conv2d", 2, 320, 320, 64, 64, 3, 2, 1, "sd-320-down-b2"),
        ("conv2d", 2, 320, 640, 32, 32, 3, 1, 1, "sd-320to640-b2"),
        ("conv2d", 1, 320, 640, 32, 32, 3, 1, 1, "sd-320to640-b1"),
        ("conv2d", 2, 640, 640, 32, 32, 3, 1, 1, "sd-640-32-b2"),
        ("conv2d", 2, 640, 640, 32, 32, 3, 2, 1, "sd-640-down-b2"),
        ("conv2d", 2, 640, 640, 16, 16, 3, 1, 1, "sd-640-16-b2"),
        # ConvTranspose2d upsampling (4x4 stride=2 & 3x3)
        ("convT2d", 2, 640, 320, 16, 16, 4, 2, 1, "sd-up-640to320-4x4-b2"),
        ("convT2d", 1, 640, 320, 16, 16, 4, 2, 1, "sd-up-640to320-4x4-b1"),
        ("convT2d", 2, 320, 128, 32, 32, 4, 2, 1, "unet-up-320to128-4x4-b2"),
        ("convT2d", 2, 128, 64, 32, 32, 4, 2, 1, "unet-up-128to64-4x4-b2"),
        ("convT2d", 16, 128, 64, 32, 32, 4, 2, 1, "unet-up-128to64-4x4-b16"),
        ("convT2d", 2, 64, 32, 64, 64, 4, 2, 1, "unet-up-64to32-4x4-b2"),
        ("convT2d", 1, 32, 3, 128, 128, 3, 1, 1, "unet-out-32to3-3x3-b1"),
    ]

total = len(shapes) * len(dtypes)
ok = 0
skipped = 0
t_start = time.perf_counter()

with torch.no_grad():
    idx = 0
    for dname, dtype in dtypes:
        for op, b, cin, cout, h, w, k, s, p, label in shapes:
            idx += 1
            try:
                x = torch.randn((b, cin, h, w), device=dev, dtype=dtype)
                if op == "conv2d":
                    layer = nn.Conv2d(cin, cout, kernel_size=k, stride=s, padding=p, bias=False).to(device=dev, dtype=dtype)
                else:
                    layer = nn.ConvTranspose2d(cin, cout, kernel_size=k, stride=s, padding=p, bias=False).to(device=dev, dtype=dtype)
                t0 = time.perf_counter()
                y = layer(x)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                _ = layer(x)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                print(
                    f"[{idx:02d}/{total:02d}] {dname:4s} {op:7s} {label:24s} "
                    f"({b}x{cin}x{h}x{w}->{cout}, k={k}s={s}) "
                    f"search={(t1 - t0) * 1e3:7.1f} ms  cached={(t2 - t1) * 1e3:6.2f} ms",
                    flush=True,
                )
                del x, y, layer
                ok += 1
            except RuntimeError as exc:
                msg = str(exc).splitlines()[0]
                print(f"[{idx:02d}/{total:02d}] {dname:4s} {op:7s} {label:24s} SKIP ({msg})", flush=True)
                torch.cuda.empty_cache()
                skipped += 1

elapsed = time.perf_counter() - t_start
print(f"\nCompleted {ok}/{total} shapes ({skipped} skipped) in {elapsed:.1f}s.")
if ok == 0:
    sys.exit(1)
PYEOF
)"

  local env_cmd=(
    env
    "MIOPEN_USER_DB_PATH=$MIOPEN_USER_DB_PATH"
    "MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_CUSTOM_CACHE_DIR"
    "MIOPEN_FIND_MODE=$MIOPEN_FIND_MODE"
    "MIOPEN_FIND_ENFORCE=$MIOPEN_FIND_ENFORCE"
    "MIOPEN_DISABLE_CACHE=0"
    "GFX803_TUNE_DTYPES=$DTYPES"
    "GFX803_TUNE_QUICK=$QUICK"
  )

  if [ -d /opt/rocm ] && [ -x /opt/venv/bin/python ]; then
    "${env_cmd[@]}" /opt/venv/bin/python -c "$py_script"
  else
    ROCM10_ROOT="$ROCM10_ROOT" "$SCRIPT_DIR/rocm-run" "${env_cmd[@]}" python -c "$py_script"
  fi

  after_entries="$(count_user_db_entries)"
  echo ""
  echo "=== Tuning Summary ==="
  echo "Entries before : ${before_entries}"
  echo "Entries after  : ${after_entries} (delta: +$((after_entries - before_entries)))"
  echo "User DB path   : ${MIOPEN_USER_DB_PATH}"
  echo "Kernel cache   : ${MIOPEN_CUSTOM_CACHE_DIR}"
}

main() {
  local cu
  cu="$(detect_polaris_cu)"
  case "$MODE" in
    check)
      audit_miopen_env "$cu"
      ;;
    apply)
      run_tuning_pass "$cu"
      ;;
  esac
}

main
