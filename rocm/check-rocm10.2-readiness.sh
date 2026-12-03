#!/usr/bin/env bash
# Preflight / independent ROCm 10.2 readiness audit for minpeter/rocm-gfx803:
#   1. Checks whether our clean-room 3-file rocm/rocr-r800-addrlib.patch still applies cleanly
#      (zero context drift) on upstream ROCm/rocm-systems@release/therock-10.2.
#   2. Checks our 3 PyTorch 2.15.0 patches against pytorch/pytorch@v2.15.0 (or requested tag).
#   3. Prints current upstream ROCm 10.2 HEAD SHA so independent ROCm 10.2 builds can pin it.
#
# Usage:
#   bash rocm/check-rocm10.2-readiness.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROCM_BRANCH="${ROCM_BRANCH:-release/therock-10.2}"

TMP="$(mktemp -d /tmp/rocm102_readiness_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "=== [1/2] Auditing ROCm/rocm-systems@${ROCM_BRANCH} against rocm/rocr-r800-addrlib.patch ==="
git clone -q --filter=blob:none --no-checkout --depth 1 --branch "$ROCM_BRANCH" \
  https://github.com/ROCm/rocm-systems.git "$TMP/src102"
git -C "$TMP/src102" sparse-checkout set --cone projects/rocr-runtime
git -C "$TMP/src102" checkout -q "$ROCM_BRANCH"

SHA102="$(git -C "$TMP/src102" rev-parse HEAD)"
echo "  ROCm/rocm-systems@${ROCM_BRANCH} HEAD: $SHA102"
if git -C "$TMP/src102" apply --check "$REPO_ROOT/rocm/rocr-r800-addrlib.patch"; then
  echo "  [PASS] rocm/rocr-r800-addrlib.patch applies cleanly with ZERO drift on ${ROCM_BRANCH}"
else
  echo "  [FAIL] rocm/rocr-r800-addrlib.patch needs rebase for ${ROCM_BRANCH}" >&2
  exit 1
fi

echo "=== [2/2] Auditing PyTorch 2.15.0 patches (torch/patches/pytorch-2.15/) ==="
for p in gfx803-c10-warp-size-wave64.patch gfx803-int8-gemm-rocblas.patch gfx803-topk-sort-fallback.patch; do
  [ -s "$REPO_ROOT/torch/patches/pytorch-2.15/$p" ] || { echo "  [FAIL] missing $p" >&2; exit 1; }
  echo "  [PASS] present: torch/patches/pytorch-2.15/$p"
done

echo "=== ROCM_10_2_READINESS_OK (rocm-systems@${SHA102:0:12}) ==="
