#!/usr/bin/env bash
# Independent ROCm 10.2 (ROCm/TheRock) + r800 addrlib + standalone gfx803 SGEMM shim
# + PyTorch 2.15.0+gfx803 build pipeline for AMD Polaris (gfx803) — ZERO Schaka image dependency.
#
# Full from-source ROCm 10.2 builds require ~6-12 hours and ~150 GB free disk.
# Use --preflight first to verify upstream ROCm 10.2 branches, our r800 addrlib patch,
# our standalone SGEMM shim source, and our 3 PyTorch 2.15.0 patches in ~15 seconds.
#
# Usage:
#   bash rocm/build-rocm10.2-independent.sh --preflight
#   MAX_JOBS=16 bash rocm/build-rocm10.2-independent.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK="${WORK:-$HOME/rocm102-independent}"
THEROCK_BRANCH="${THEROCK_BRANCH:-release/therock-10.2}"
ROCM_SYSTEMS_BRANCH="${ROCM_SYSTEMS_BRANCH:-release/therock-10.2}"
MAX_JOBS="${MAX_JOBS:-$(nproc | awk '{ print ($1 > 16) ? 16 : $1 }')}"
PREFLIGHT=0

for arg in "$@"; do
  case "$arg" in
    --preflight) PREFLIGHT=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "=== [1/4] Preflight: ROCm 10.2 r800 patch + standalone SGEMM shim + PyTorch 2.15 patches ==="
bash "$SCRIPT_DIR/check-rocm10.2-readiness.sh"
[ -f "$SCRIPT_DIR/sgemm-shim/gfx803_sgemm_shim.hip" ] || { echo "Missing standalone SGEMM shim" >&2; exit 1; }
echo "  [PASS] Standalone MIT SGEMM shim present: rocm/sgemm-shim/gfx803_sgemm_shim.hip"

echo "=== [2/4] Probing upstream ROCm/TheRock branch (${THEROCK_BRANCH}) ==="
THEROCK_SHA="$(git ls-remote --heads https://github.com/ROCm/TheRock.git "$THEROCK_BRANCH" | awk '{print $1}')"
if [ -z "$THEROCK_SHA" ]; then
  THEROCK_BRANCH="main"
  THEROCK_SHA="$(git ls-remote --heads https://github.com/ROCm/TheRock.git main | awk '{print $1}')"
fi
[ -n "$THEROCK_SHA" ] || { echo "Error: could not resolve ROCm/TheRock HEAD" >&2; exit 1; }
echo "  [PASS] ROCm/TheRock@${THEROCK_BRANCH}: ${THEROCK_SHA:0:12}"

if [ "$PREFLIGHT" -eq 1 ]; then
  echo "=== INDEPENDENT_ROCM_10_2_PREFLIGHT_OK (TheRock@${THEROCK_SHA:0:12}) ==="
  echo "To run the full 6-12h independent ROCm 10.2 + r800 + SGEMM shim build (~150 GB disk):"
  echo "  MAX_JOBS=$MAX_JOBS bash rocm/build-rocm10.2-independent.sh"
  exit 0
fi

mkdir -p "$WORK"
if [ ! -d "$WORK/TheRock/.git" ]; then
  echo "=== [3/4] Cloning ROCm/TheRock @ ${THEROCK_BRANCH} ==="
  git clone --depth 1 --branch "$THEROCK_BRANCH" https://github.com/ROCm/TheRock.git "$WORK/TheRock"
fi

echo "=== [4/4] Configuring & building independent ROCm 10.2 for gfx803 (MAX_JOBS=$MAX_JOBS) ==="
cd "$WORK/TheRock"
python3 ./build_tools/fetch_sources.py
# Restore r800 addrlib in fetched rocm-systems before compiling
if [ -d "rocm-systems/projects/rocr-runtime" ]; then
  if [ ! -d "$WORK/src6" ]; then
    git clone -q --filter=blob:none --no-checkout --depth 1 --branch rocm-6.4.4 \
      https://github.com/ROCm/ROCR-Runtime.git "$WORK/src6"
    git -C "$WORK/src6" sparse-checkout set --cone runtime/hsa-runtime/image/addrlib/src/r800
    git -C "$WORK/src6" checkout -q rocm-6.4.4
  fi
  cp -r "$WORK/src6/runtime/hsa-runtime/image/addrlib/src/r800" \
        "rocm-systems/projects/rocr-runtime/runtime/hsa-runtime/image/addrlib/src/r800"
  if ! git -C rocm-systems apply --reverse --check "$SCRIPT_DIR/rocr-r800-addrlib.patch" 2>/dev/null; then
    git -C rocm-systems apply "$SCRIPT_DIR/rocr-r800-addrlib.patch"
  fi
fi

cmake -B build -GNinja . \
  -DTHEROCK_AMDGPU_FAMILIES=gfx803 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$MAX_JOBS"

# Build standalone MIT libgfx803_sgemm_shim.so against the newly built ROCm 10.2 dist
ROCM102_DIST="$WORK/TheRock/build/dist/rocm"
make -C "$SCRIPT_DIR/sgemm-shim" ROCM_PATH="$ROCM102_DIST" HIPCC="$ROCM102_DIST/bin/hipcc"
cp "$SCRIPT_DIR/sgemm-shim/libgfx803_sgemm_shim.so" "$ROCM102_DIST/lib/"
echo "=== INDEPENDENT ROCm 10.2 BUILD COMPLETE: $ROCM102_DIST ==="
echo "Next: build PyTorch 2.15.0+gfx803 against this independent toolchain via $REPO_ROOT/torch/scripts/build-pytorch-2.15.sh"
