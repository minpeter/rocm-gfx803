#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
BLENDER_DIR="${1:-$HOME/.local/opt/blender-5.2}"
ROCM_DIR="${ROCM_DIR:-/opt/rocm-6.4.4}"
SHIM_DIR="$BLENDER_DIR/lib-gfx803"
SRC_DIR="$BLENDER_DIR/5.2/scripts/addons_core/cycles/source"
LIB_DIR="$BLENDER_DIR/5.2/scripts/addons_core/cycles/lib"

GFX_BLOCK_THREADS="${GFX_BLOCK_THREADS:-256}"
GFX_MAX_REGISTERS="${GFX_MAX_REGISTERS:-84}"

for cmd in gcc zstd python3; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "ERROR: Missing required tool: $cmd" >&2; exit 1; }
done
if [ ! -x "$ROCM_DIR/bin/hipcc" ] || [ ! -f "$ROCM_DIR/lib/libamdhip64.so.6" ]; then
  echo "ERROR: Expected ROCm 6.4.x at ROCM_DIR=$ROCM_DIR" >&2
  exit 1
fi
if [ ! -f "$SRC_DIR/kernel/device/hip/kernel.cpp" ]; then
  echo "ERROR: Cycles HIP kernel source not found under $SRC_DIR" >&2
  exit 1
fi

SHIM_SRC="$SHIM_DIR/hip_gfx803_shim.c"
if [ ! -f "$SHIM_SRC" ] && [ -f "$SCRIPT_DIR/hip_gfx803_shim.c" ]; then
  SHIM_SRC="$SCRIPT_DIR/hip_gfx803_shim.c"
fi
if [ ! -f "$SHIM_SRC" ]; then
  echo "ERROR: hip_gfx803_shim.c not found in $SHIM_DIR or $SCRIPT_DIR" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d /tmp/blender-gfx803-build.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[1/5] Staging libamdhip64.so gfx803 shim (ROCM_DIR=$ROCM_DIR)..."
gcc -shared -fPIC -O2 \
  -I"$ROCM_DIR/include" -D__HIP_PLATFORM_AMD__ \
  -DROCM_HIP_LIB="\"$ROCM_DIR/lib/libamdhip64.so.6\"" \
  "$SHIM_SRC" \
  -Wl,--no-as-needed "$ROCM_DIR/lib/libamdhip64.so.6" "$ROCM_DIR/lib/libhsa-runtime64.so.1" \
  -Wl,-rpath,"$ROCM_DIR/lib" \
  -ldl -lpthread \
  -o "$TMP_DIR/libamdhip64.so"

echo "[2/5] Preparing verified Cycles config.h override (${GFX_BLOCK_THREADS} threads / ${GFX_MAX_REGISTERS} max VGPRs)..."
mkdir -p "$TMP_DIR/inc/kernel/device/hip"
sed -e "s/#define GPU_KERNEL_BLOCK_NUM_THREADS 1024/#define GPU_KERNEL_BLOCK_NUM_THREADS ${GFX_BLOCK_THREADS}/" \
    -e "s/#define GPU_KERNEL_MAX_REGISTERS 64/#define GPU_KERNEL_MAX_REGISTERS ${GFX_MAX_REGISTERS}/" \
  "$SRC_DIR/kernel/device/hip/config.h" > "$TMP_DIR/inc/kernel/device/hip/config.h"

grep -q "^#define GPU_KERNEL_BLOCK_NUM_THREADS ${GFX_BLOCK_THREADS}$" "$TMP_DIR/inc/kernel/device/hip/config.h" \
  || { echo "ERROR: Failed to patch GPU_KERNEL_BLOCK_NUM_THREADS in config.h" >&2; exit 1; }
grep -q "^#define GPU_KERNEL_MAX_REGISTERS ${GFX_MAX_REGISTERS}$" "$TMP_DIR/inc/kernel/device/hip/config.h" \
  || { echo "ERROR: Failed to patch GPU_KERNEL_MAX_REGISTERS in config.h" >&2; exit 1; }

echo "[3/5] Compiling Cycles HIP kernel for gfx803 (-mcode-object-version=4 -O3)..."
"$ROCM_DIR/bin/hipcc" \
  --offload-arch=gfx803 \
  -mcode-object-version=4 \
  --genco \
  "$SRC_DIR/kernel/device/hip/kernel.cpp" \
  -D CCL_NAMESPACE_BEGIN= \
  -D CCL_NAMESPACE_END= \
  -D HIPCC \
  -D WITH_NANOVDB \
  -I "$TMP_DIR/inc" \
  -I "$SRC_DIR" \
  -Wno-parentheses-equality \
  -Wno-unused-value \
  -ffast-math \
  -O3 \
  -std=c++17 \
  -o "$TMP_DIR/kernel_gfx803.fatbin"

echo "[4/5] Running ELF regression gates (COV4 ABI check, page-0 check & launch bounds check)..."
"$ROCM_DIR/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx803 \
  --input="$TMP_DIR/kernel_gfx803.fatbin" \
  --output="$TMP_DIR/kernel_gfx803.elf"

"$ROCM_DIR/lib/llvm/bin/llvm-readelf" -h "$TMP_DIR/kernel_gfx803.elf" > "$TMP_DIR/elf_hdr.txt"
grep -qE 'ABI Version:\s*2$' "$TMP_DIR/elf_hdr.txt" \
  || { echo "ERROR: Expected COV4 (ELF ABI Version 2) in gfx803 ELF!" >&2; exit 1; }

"$ROCM_DIR/lib/llvm/bin/llvm-objdump" -d "$TMP_DIR/kernel_gfx803.elf" > "$TMP_DIR/kernel_gfx803.dis"
BAD_PAGE0="$(grep -cE 's_mov_b(32|64) .*, 0xc[08]\b' "$TMP_DIR/kernel_gfx803.dis" || true)"
if [ "$BAD_PAGE0" -ne 0 ]; then
  echo "ERROR: Found $BAD_PAGE0 page-0 (0xc0/0xc8) codegen bugs in gfx803 ELF!" >&2
  exit 1
fi

"$ROCM_DIR/lib/llvm/bin/llvm-readelf" --notes "$TMP_DIR/kernel_gfx803.elf" > "$TMP_DIR/elf_notes.txt"
python3 - "$TMP_DIR/elf_notes.txt" "$GFX_BLOCK_THREADS" "$GFX_MAX_REGISTERS" << 'PYEOF'
import re, sys
notes_path, exp_blk, max_reg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
text = open(notes_path).read()
blocks = text.split("\n  - .args:")
found = None
for b in blocks:
    if re.search(r'\.name:\s+kernel_gpu_integrator_shade_surface\s*$', b, re.M):
        found = b
        break
assert found is not None, "kernel_gpu_integrator_shade_surface metadata not found"
m_blk = re.search(r'\.max_flat_workgroup_size:\s+(\d+)\s*$', found, re.M)
m_reg = re.search(r'\.vgpr_count:\s+(\d+)\s*$', found, re.M)
assert m_blk and int(m_blk.group(1)) == exp_blk, f"Expected max_flat_workgroup_size={exp_blk}, got {m_blk and m_blk.group(1)}"
assert m_reg and int(m_reg.group(1)) <= max_reg, f"Expected vgpr_count<={max_reg}, got {m_reg and m_reg.group(1)}"
print(f"  Verified: COV4 ABI v2, 0 page-0 bugs, shade_surface wg={m_blk.group(1)} vgpr={m_reg.group(1)}.")
PYEOF

zstd -19 -f "$TMP_DIR/kernel_gfx803.fatbin" -o "$TMP_DIR/kernel_gfx803.fatbin.zst"

echo "[5/5] Atomically installing staged artifacts and isolating OIDN HIP plugin..."
mkdir -p "$SHIM_DIR/disabled"
if [ "$SHIM_SRC" != "$SHIM_DIR/hip_gfx803_shim.c" ]; then
  cp -a "$SHIM_SRC" "$SHIM_DIR/hip_gfx803_shim.c.new.$$"
  mv -f "$SHIM_DIR/hip_gfx803_shim.c.new.$$" "$SHIM_DIR/hip_gfx803_shim.c"
fi
for oidn_hip in "$BLENDER_DIR/lib"/libOpenImageDenoise_device_hip.so*; do
  if [ -e "$oidn_hip" ]; then
    mv -f "$oidn_hip" "$SHIM_DIR/disabled/"
  fi
done

cp -a "$TMP_DIR/libamdhip64.so" "$SHIM_DIR/libamdhip64.so.new.$$"
mv -f "$SHIM_DIR/libamdhip64.so.new.$$" "$SHIM_DIR/libamdhip64.so"

cp -a "$TMP_DIR/libamdhip64.so" "$BLENDER_DIR/lib/libamdhip64.so.new.$$"
mv -f "$BLENDER_DIR/lib/libamdhip64.so.new.$$" "$BLENDER_DIR/lib/libamdhip64.so"

cp -a "$TMP_DIR/kernel_gfx803.fatbin.zst" "$LIB_DIR/kernel_gfx803.fatbin.zst.new.$$"
mv -f "$LIB_DIR/kernel_gfx803.fatbin.zst.new.$$" "$LIB_DIR/kernel_gfx803.fatbin.zst"

BLENDER_VER="$("$BLENDER_DIR/blender" --version 2>/dev/null | head -n 6 || true)"
HIPCC_VER="$("$ROCM_DIR/bin/hipcc" --version 2>/dev/null | head -n 2 || true)"
{
  echo "built_at=$(date -Is)"
  echo "rocm_dir=$ROCM_DIR"
  echo "code_object_version=4"
  echo "block_threads=$GFX_BLOCK_THREADS"
  echo "max_registers=$GFX_MAX_REGISTERS"
  echo "shim_sha256=$(sha256sum "$BLENDER_DIR/lib/libamdhip64.so" | awk '{print $1}')"
  echo "kernel_sha256=$(sha256sum "$LIB_DIR/kernel_gfx803.fatbin.zst" | awk '{print $1}')"
  echo "--- hipcc --version ---"
  echo "$HIPCC_VER"
  echo "--- blender --version ---"
  echo "$BLENDER_VER"
} > "$SHIM_DIR/build_info.txt.new.$$"
mv -f "$SHIM_DIR/build_info.txt.new.$$" "$SHIM_DIR/build_info.txt"

ls -lh "$BLENDER_DIR/lib/libamdhip64.so" "$LIB_DIR/kernel_gfx803.fatbin.zst" "$SHIM_DIR/build_info.txt"
echo "Done."
