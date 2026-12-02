#!/usr/bin/env bash
# Build ROCR-Runtime (libhsa-runtime64) for the Schaka/rocm-gfx803 ROCm 10.1 rootfs with gfx8 image support restored.
#
# ROCm 7+ deleted addrlib's r800 backend (SI/CI/VI address library) from ROCr's image extension. On gfx803 the image
# manager then cannot create its address library, every image dimension query fails with OUT_OF_RESOURCES, and the
# fork's CLR turns image support off ("Image extension queries failed"): Cycles cannot create textures. This script
# rebuilds the fork's exact ROCr (same rocm-systems commit, same gfx803 patches, in the same order) plus the r800
# backend copied back from ROCm 6.4.4, and installs it to $ROCR10_PREFIX (the rootfs's own /opt/rocm is left untouched).
# Use it by putting $ROCR10_PREFIX/lib first on LD_LIBRARY_PATH inside rocm/rocm10-chroot.
#
# Usage: rocm/build-rocr10.sh
# Env overrides (must resolve under $HOME, which rocm10-chroot bind-mounts):
#   WORK           Build workspace directory (default: $HOME/rocr-build)
#   ROCR10_PREFIX  Install prefix (default: $HOME/rocm10/rocr-gfx803; legacy alias: PREFIX)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
W="${WORK:-$HOME/rocr-build}"
ROCR10_PREFIX="${ROCR10_PREFIX:-${PREFIX:-$HOME/rocm10/rocr-gfx803}}"
PATCH_FILE="$SCRIPT_DIR/rocr-r800-addrlib.patch"

[ -f "$PATCH_FILE" ] || { echo "Error: missing patch file: $PATCH_FILE" >&2; exit 1; }

HOME_REAL="$(realpath -m "$HOME")"
W_REAL="$(realpath -m "$W")"
PREFIX_REAL="$(realpath -m "$ROCR10_PREFIX")"

case "$W_REAL" in
  "$HOME_REAL"/*) W_CHROOT="$HOME/${W_REAL#"$HOME_REAL"/}" ;;
  *)
    echo "Error: WORK ($W -> $W_REAL) must resolve to a subdirectory under \$HOME ($HOME_REAL) because rocm10-chroot only bind-mounts \$HOME." >&2
    exit 1
    ;;
esac

case "$PREFIX_REAL" in
  "$HOME_REAL"/*) PREFIX_CHROOT="$HOME/${PREFIX_REAL#"$HOME_REAL"/}" ;;
  *)
    echo "Error: ROCR10_PREFIX ($ROCR10_PREFIX -> $PREFIX_REAL) must resolve to a subdirectory under \$HOME ($HOME_REAL) because rocm10-chroot only bind-mounts \$HOME." >&2
    exit 1
    ;;
esac

ROCM_SYSTEMS_REF=7da43026e4f2ef7600433c38c820732f7a205d22   # io.rocm.gfx803.pins of the rootfs image
FORK_REV=8fdcf7b1305d0cfc6fc8c1fc7b1bfb5f73494e78           # io.rocm.gfx803.source-rev of the rootfs image
FORK_PATCHES="hsa-agent-rejects-legacy-doorbell opencl-gfx8-hardcoded-rejection sdma-doorbell-missing-sfence
  va-reuse-defer va-reuse-defer-mapping va-reuse-defer-noremap pinned-release-system-scope
  graph-replay-batch-chunk-deadlock d2h-staged-copy d2h-null-dsthost aql-ring-queue-full-workaround
  gfx803-tc-invalidate-acquire-mem"                          # order from the fork's scripts/build/rocr-clr.sh

mkdir -p "$W_REAL" && cd "$W_REAL"
rm -rf src10 src6 fork
git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/rocm-systems.git src10
git -C src10 sparse-checkout set --cone projects/rocr-runtime projects/clr
git -C src10 checkout -q "$ROCM_SYSTEMS_REF"
git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/ROCR-Runtime.git src6
git -C src6 sparse-checkout set --cone runtime/hsa-runtime/image/addrlib/src/r800
git -C src6 checkout -q rocm-6.4.4
git clone -q --filter=blob:none https://github.com/Schaka/rocm-gfx803 fork
git -C fork checkout -q "$FORK_REV"

for p in $FORK_PATCHES; do
  sh "fork/patches/rocm-systems/$p.sh" "$W_REAL/src10"
done

R="src10/projects/rocr-runtime/runtime/hsa-runtime"
cp -r src6/runtime/hsa-runtime/image/addrlib/src/r800 "$R/image/addrlib/src/r800"
git -C "$W_REAL/src10" apply --check "$PATCH_FILE"
git -C "$W_REAL/src10" apply "$PATCH_FILE"
echo "r800 addrlib restored via $(basename "$PATCH_FILE")"

# Build inside the 10.1 rootfs: its clang builds the image blit kernels (gfx803 is in their target list) and the
# result must link against the rootfs's glibc.
# shellcheck disable=SC2016
"$SCRIPT_DIR/rocm10-chroot" bash -euc '
  w="$1"
  prefix="$2"
  cd "$w/src10/projects/rocr-runtime"
  rm -rf build
  cmake -S . -B build -G Ninja \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm \
    -DCMAKE_C_COMPILER=gcc \
    -DCMAKE_CXX_COMPILER=g++ >/dev/null
  cmake --build build -j"$(nproc)"
  cmake --install build >/dev/null
' _ "$W_CHROOT" "$PREFIX_CHROOT"
ls -la "$PREFIX_REAL/lib/"libhsa-runtime64.so*
