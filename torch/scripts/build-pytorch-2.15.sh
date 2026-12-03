#!/usr/bin/env bash
# Reproducibly build PyTorch 2.15.0 for AMD Polaris (gfx803) inside the ROCm 10.1 rootfs
# without mutating the rootfs on disk.
#
# Patches applied cleanly on pytorch/pytorch@v2.15.0:
#   1. gfx803-c10-warp-size-wave64.patch  (fixes C10_WARP_SIZE=64 for __GFX8__ wave64)
#   2. gfx803-int8-gemm-rocblas.patch     (routes torch._int_mm to rocBLAS on gfx803)
#   3. gfx803-topk-sort-fallback.patch    (fixes torch.topk page-0 GPU VM fault natively in C++)
#
# Uses a private mount-namespace overlay on /opt/rocm/lib/llvm/bin/clang++ so TensorTopK.hip
# compiles at -O0 (avoiding ROCm 10.1 clang 24 SelectionDAG OOM on gfx803) while keeping the
# rootfs clean on disk.
#
# Usage:
#   bash torch/scripts/build-pytorch-2.15.sh
# Env overrides:
#   WORK            Build workspace under $HOME (default: $HOME/pytorch215-build)
#   OUT_DIR         Output wheel directory under $HOME (default: $WORK/dist)
#   ROCM10_ROOT     ROCm 10.1 rootfs (default: $HOME/rocm10/rootfs)
#   MAX_JOBS        Parallel build jobs (default: min(nproc, 16))
#   PYTORCH_TAG     PyTorch git tag (default: v2.15.0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PATCH_DIR="$(cd "$SCRIPT_DIR/../patches/pytorch-2.15" && pwd)"
ROCM10_ROOT="${ROCM10_ROOT:-$HOME/rocm10/rootfs}"
WORK="${WORK:-$HOME/pytorch215-build}"
OUT_DIR="${OUT_DIR:-$WORK/dist}"
PYTORCH_TAG="${PYTORCH_TAG:-v2.15.0}"
MAX_JOBS="${MAX_JOBS:-$(nproc | awk '{ print ($1 > 16) ? 16 : $1 }')}"

[ -d "$ROCM10_ROOT/opt/rocm" ] || { echo "Error: ROCm 10.1 rootfs not found at $ROCM10_ROOT" >&2; exit 1; }
for p in gfx803-c10-warp-size-wave64.patch gfx803-int8-gemm-rocblas.patch gfx803-topk-sort-fallback.patch; do
  [ -f "$PATCH_DIR/$p" ] || { echo "Error: missing patch $PATCH_DIR/$p" >&2; exit 1; }
done

mkdir -p "$WORK" "$OUT_DIR"

# 1. Clone PyTorch v2.15.0 (shallow + needed shallow submodules only; skips unused CK/FA/AITER/CUTLASS)
if [ ! -d "$WORK/pytorch/.git" ]; then
  echo "[1/4] Cloning pytorch/pytorch @ $PYTORCH_TAG..."
  git clone --depth 1 --branch "$PYTORCH_TAG" https://github.com/pytorch/pytorch.git "$WORK/pytorch"
  git -C "$WORK/pytorch" submodule update --init --recursive --depth 1 --jobs 8 -- \
    android/libs/fbjni third_party/FP16 third_party/FXdiv third_party/NNPACK third_party/NVTX \
    third_party/VulkanMemoryAllocator third_party/XNNPACK third_party/benchmark third_party/cpp-httplib \
    third_party/cpuinfo third_party/cudnn_frontend third_party/fbgemm third_party/flatbuffers \
    third_party/fmt third_party/gemmlowp/gemmlowp third_party/gloo third_party/googletest \
    third_party/ideep third_party/ittapi third_party/kleidiai third_party/mimalloc \
    third_party/mslk third_party/nlohmann third_party/onnx third_party/pocketfft third_party/protobuf \
    third_party/psimd third_party/pthreadpool third_party/pybind11 third_party/python-peachpy \
    third_party/sleef third_party/tensorpipe
fi
# Ensure scikit-build-core's project.license-files check passes even when disabled
# CK/FlashAttention/CUTLASS nested submodules are skipped.
for lic_pair in \
  "third_party/flash-attention/third_party/aiter/3rdparty/composable_kernel/LICENSE:third_party/composable_kernel/LICENSE" \
  "third_party/mslk/external/composable_kernel/LICENSE:third_party/composable_kernel/LICENSE" \
  "third_party/mslk/external/cutlass/LICENSE.txt:third_party/cutlass/LICENSE.txt"; do
  dst="$WORK/pytorch/${lic_pair%%:*}"
  src="$WORK/pytorch/${lic_pair##*:}"
  if [ ! -f "$dst" ]; then
    mkdir -p "$(dirname "$dst")"
    if [ -f "$src" ]; then
      cp "$src" "$dst"
    else
      printf 'See upstream submodule license (component disabled for gfx803 build).\n' > "$dst"
    fi
  fi
done

echo "[2/4] Ensuring gfx803 patches are applied (wave64, int8 rocBLAS, TensorTopK sort fallback)..."
for p in gfx803-c10-warp-size-wave64.patch gfx803-int8-gemm-rocblas.patch gfx803-topk-sort-fallback.patch; do
  if git -C "$WORK/pytorch" apply --reverse --check "$PATCH_DIR/$p" 2>/dev/null; then
    echo "  already applied $p (preserving mtime for incremental builds)"
  else
    git -C "$WORK/pytorch" apply --check "$PATCH_DIR/$p"
    git -C "$WORK/pytorch" apply "$PATCH_DIR/$p"
    echo "  applied $p"
  fi
done

# Stage OpenBLAS headers + unversioned .so symlinks under $WORK/openblas-home when the slim
# runtime rootfs ships libopenblas.so.0 / liblapack.so.3 without -dev headers, so CMake enables
# CPU BLAS + LAPACK (matching Schaka's 2.14 wheel) without mutating $ROCM10_ROOT.
if [ ! -f "$ROCM10_ROOT/usr/include/cblas.h" ] && [ ! -f "$WORK/openblas-home/include/cblas.h" ] \
   && [ -e "$ROCM10_ROOT/usr/lib/x86_64-linux-gnu/libopenblas.so.0" ] \
   && command -v apt-get >/dev/null && command -v dpkg-deb >/dev/null; then
  echo "[2.5/4] Staging OpenBLAS headers into $WORK/openblas-home..."
  mkdir -p "$WORK/openblas-home/include" "$WORK/openblas-home/lib" "$WORK/openblas-deb"
  (cd "$WORK/openblas-deb" && apt-get download libopenblas-pthread-dev && dpkg-deb -x libopenblas-pthread-dev_*.deb extracted)
  cp -a "$WORK/openblas-deb/extracted"/usr/include/x86_64-linux-gnu/openblas-pthread/*.h "$WORK/openblas-home/include/"
  ln -sf /usr/lib/x86_64-linux-gnu/libopenblas.so.0 "$WORK/openblas-home/lib/libopenblas.so"
  ln -sf /usr/lib/x86_64-linux-gnu/liblapack.so.3 "$WORK/openblas-home/lib/liblapack.so"
  ln -sf /usr/lib/x86_64-linux-gnu/libblas.so.3 "$WORK/openblas-home/lib/libblas.so"
fi

# 2. Prepare isolated build venv (inherits Python 3.12 from /opt/venv without touching rootfs /opt/venv)
echo "[3/4] Preparing build venv & compiling PyTorch $PYTORCH_TAG (MAX_JOBS=$MAX_JOBS)..."
sudo cp /etc/resolv.conf "$ROCM10_ROOT/etc/resolv.conf"
grep -q "^$(id -un):" "$ROCM10_ROOT/etc/passwd" || getent passwd "$(id -un)" | sudo tee -a "$ROCM10_ROOT/etc/passwd" >/dev/null
for g in $(id -Gn); do
  grep -q "^$g:" "$ROCM10_ROOT/etc/group" || getent group "$g" | sudo tee -a "$ROCM10_ROOT/etc/group" >/dev/null
done

OVERLAY="$(mktemp -d /tmp/rocm10_llvm_overlay_XXXXXX)"
trap 'sudo rm -rf "$OVERLAY"' EXIT

# shellcheck disable=SC2016
sudo unshare --mount --propagation private -- bash -euc '
  root=$1 home=$2 spec=$3 groups=$4 work=$5 out_dir=$6 jobs=$7 tag=$8 overlay=$9
  mount -t proc proc "$root/proc"
  for d in /sys /dev /run /tmp; do mkdir -p "$root$d"; mount --rbind "$d" "$root$d"; done
  mkdir -p "$root$home"; mount --bind "$home" "$root$home"

  # Ephemeral overlayfs on /opt/rocm/core-10.1/lib/llvm/bin inside this private mount namespace ONLY:
  # replaces clang++ with a thin wrapper passing -O0 for TensorTopK.hip (clang 24 gfx803 SelectionDAG
  # OOM workaround) while keeping clang at its real path ($ORIGIN/../lib intact) and rootfs untouched.
  llvm_bin="$(readlink -f "$root/opt/rocm/core-10.1/lib/llvm/bin")"
  mkdir -p "$overlay/upper" "$overlay/work"
  mount -t overlay overlay -o "lowerdir=$llvm_bin,upperdir=$overlay/upper,workdir=$overlay/work" "$llvm_bin"
  rm -f "$llvm_bin/clang++"
  cat > "$llvm_bin/clang++" <<'\''WRAP'\''
#!/bin/bash
case "$*" in
  *TensorTopK.hip*) exec -a /opt/rocm/core-10.1/lib/llvm/bin/clang++ /opt/rocm/core-10.1/lib/llvm/bin/clang "$@" -O0 ;;
  *) exec -a /opt/rocm/core-10.1/lib/llvm/bin/clang++ /opt/rocm/core-10.1/lib/llvm/bin/clang "$@" ;;
esac
WRAP
  chmod +x "$llvm_bin/clang++"

  exec chroot --userspec="$spec" --groups="$groups" "$root" /usr/bin/env -i \
    HOME="$home" USER="${SUDO_USER:-}" \
    PATH="/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin" \
    LANG=C.UTF-8 TERM="${TERM:-dumb}" \
    ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm \
    bash -euc '\''
      set -o pipefail
      work="$1"; out_dir="$2"; jobs="$3"; tag="$4"
      /opt/rocm/core-10.1/lib/llvm/bin/clang++ --version | head -n 1
      if [ ! -x "$work/bvenv/bin/python" ]; then
        /opt/venv/bin/python -m venv "$work/bvenv"
      fi
      "$work/bvenv/bin/pip" install -q --upgrade pip
      "$work/bvenv/bin/pip" install -q build wheel setuptools "scikit-build-core>=1.0" ninja cmake \
        pyyaml "typing_extensions>=4.13.0" "packaging>=24.2" numpy six psutil optree sympy networkx jinja2 filelock fsspec
      export PATH="$work/bvenv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"
      cd "$work/pytorch"
      ulimit -s unlimited
      # Run HIPify once if not yet hipified
      if [ ! -f build/.hipified_v215 ]; then
        python3 tools/amd_build/build_amd.py
        mkdir -p build && touch build/.hipified_v215
      fi
      ver="${tag#v}"
      blas_env=()
      if [ -f "$work/openblas-home/include/cblas.h" ] && [ -e "$work/openblas-home/lib/libopenblas.so" ]; then
        blas_env=(BLAS=OpenBLAS OpenBLAS_HOME="$work/openblas-home" CMAKE_LIBRARY_PATH="$work/openblas-home/lib")
      fi
      env "${blas_env[@]}" \
          USE_ROCM=1 USE_CUDA=0 ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm \
          PYTORCH_ROCM_ARCH=gfx803 \
          PYTORCH_BUILD_VERSION="${ver}+gfx803" \
          PYTORCH_BUILD_NUMBER=1 \
          MAX_JOBS="$jobs" \
          USE_MKLDNN=0 USE_NINJA=1 \
          USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 \
          USE_DISTRIBUTED=1 USE_NCCL=0 USE_RCCL=0 \
          USE_ROCM_CK_GEMM=0 USE_ROCM_CK_SDPA=0 \
          USE_KINETO=0 BUILD_TEST=0 \
          "$work/bvenv/bin/python" -m build --wheel --no-isolation --outdir "$out_dir"
    '\'' _ "$work" "$out_dir" "$jobs" "$tag"
' _ "$ROCM10_ROOT" "$HOME" "$(id -u):$(id -g)" "$(id -G | tr ' ' ',')" "$WORK" "$OUT_DIR" "$MAX_JOBS" "$PYTORCH_TAG" "$OVERLAY"

echo "[4/4] Built wheels:"
ls -lh "$OUT_DIR"/torch-*.whl
