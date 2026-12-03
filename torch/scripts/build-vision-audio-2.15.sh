#!/usr/bin/env bash
# Build ABI-matched torchvision + torchaudio wheels against our PyTorch 2.15.0+gfx803 wheel
# inside the ROCm 10.1 rootfs without mutating the rootfs on disk.
#
# Usage:
#   bash torch/scripts/build-vision-audio-2.15.sh
set -euo pipefail

ROCM10_ROOT="${ROCM10_ROOT:-$HOME/rocm10/rootfs-pr13}"
[ -d "$ROCM10_ROOT/opt/rocm" ] || ROCM10_ROOT="$HOME/rocm10/rootfs"
WORK="${WORK:-$HOME/pytorch215-build}"
OUT_DIR="${OUT_DIR:-$WORK/dist}"
VISION_TAG="${VISION_TAG:-v0.29.2}"
AUDIO_TAG="${AUDIO_TAG:-v2.11.1}"
MAX_JOBS="${MAX_JOBS:-$(nproc | awk '{ print ($1 > 16) ? 16 : $1 }')}"

TORCH_WHL="$(find "$OUT_DIR" -maxdepth 1 -name 'torch-2.15.0+gfx803-*.whl' -print -quit 2>/dev/null || true)"
[ -f "$TORCH_WHL" ] || { echo "Error: build torch-2.15.0+gfx803 wheel first via torch/scripts/build-pytorch-2.15.sh" >&2; exit 1; }

mkdir -p "$WORK" "$OUT_DIR"

if [ ! -d "$WORK/vision/.git" ]; then
  echo "[1/3] Cloning pytorch/vision @ $VISION_TAG..."
  git clone --depth 1 --branch "$VISION_TAG" https://github.com/pytorch/vision.git "$WORK/vision"
fi
if [ ! -d "$WORK/audio/.git" ]; then
  echo "[1/3] Cloning pytorch/audio @ $AUDIO_TAG..."
  git clone --depth 1 --branch "$AUDIO_TAG" https://github.com/pytorch/audio.git "$WORK/audio"
fi

echo "[2/3] Building torchvision ($VISION_TAG) & torchaudio ($AUDIO_TAG) for gfx803 (MAX_JOBS=$MAX_JOBS)..."
sudo cp /etc/resolv.conf "$ROCM10_ROOT/etc/resolv.conf"
grep -q "^$(id -un):" "$ROCM10_ROOT/etc/passwd" || getent passwd "$(id -un)" | sudo tee -a "$ROCM10_ROOT/etc/passwd" >/dev/null
for g in $(id -Gn); do
  grep -q "^$g:" "$ROCM10_ROOT/etc/group" || getent group "$g" | sudo tee -a "$ROCM10_ROOT/etc/group" >/dev/null
done

# shellcheck disable=SC2016
sudo unshare --mount --propagation private -- bash -euc '
  root=$1 home=$2 spec=$3 groups=$4 work=$5 out_dir=$6 jobs=$7 torch_whl=$8 vtag=$9 atag=${10}
  mount -t proc proc "$root/proc"
  for d in /sys /dev /run /tmp; do mkdir -p "$root$d"; mount --rbind "$d" "$root$d"; done
  mkdir -p "$root$home"; mount --bind "$home" "$root$home"

  exec chroot --userspec="$spec" --groups="$groups" "$root" /usr/bin/env -i \
    HOME="$home" USER="${SUDO_USER:-}" \
    PATH="/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin" \
    LANG=C.UTF-8 TERM="${TERM:-dumb}" \
    ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm \
    HSA_OVERRIDE_GFX_VERSION=8.0.3 ROC_ENABLE_PRE_VEGA=1 \
    bash -euc '\''
      set -o pipefail
      work="$1"; out_dir="$2"; jobs="$3"; torch_whl="$4"; vtag="$5"; atag="$6"
      if [ ! -x "$work/va-venv/bin/python" ]; then
        /opt/venv/bin/python -m venv "$work/va-venv"
      fi
      "$work/va-venv/bin/pip" install -q --upgrade pip wheel setuptools ninja cmake packaging numpy pillow \
        typing_extensions filelock sympy networkx jinja2 fsspec
      "$work/va-venv/bin/pip" install -q --no-deps --force-reinstall "$torch_whl"
      export PATH="$work/va-venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"

      echo "--- Building torchvision ${vtag#v}+gfx803 ---"
      cd "$work/vision"
      env FORCE_CUDA=1 USE_ROCM=1 ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm \
          PYTORCH_ROCM_ARCH=gfx803 MAX_JOBS="$jobs" \
          BUILD_VERSION="${vtag#v}+gfx803" \
          TORCHVISION_USE_NVJPEG=0 TORCHVISION_USE_VIDEO_CODEC=0 TORCHVISION_USE_FFMPEG=0 \
          "$work/va-venv/bin/pip" wheel --no-build-isolation --no-deps -w "$out_dir" .

      echo "--- Building torchaudio ${atag#v}+gfx803 ---"
      cd "$work/audio"
      env USE_ROCM=1 USE_CUDA=0 ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm \
          PYTORCH_ROCM_ARCH=gfx803 MAX_JOBS="$jobs" \
          BUILD_VERSION="${atag#v}+gfx803" \
          BUILD_SOX=0 BUILD_KALDI=0 BUILD_RNNT=0 USE_FFMPEG=0 USE_OPENMP=1 \
          "$work/va-venv/bin/pip" wheel --no-build-isolation --no-deps -w "$out_dir" .
    '\'' _ "$work" "$out_dir" "$jobs" "$torch_whl" "$vtag" "$atag"
' _ "$ROCM10_ROOT" "$HOME" "$(id -u):$(id -g)" "$(id -G | tr ' ' ',')" "$WORK" "$OUT_DIR" "$MAX_JOBS" "$TORCH_WHL" "$VISION_TAG" "$AUDIO_TAG"

echo "[3/3] Built PyTorch 2.15 ecosystem wheels:"
ls -lh "$OUT_DIR"/*.whl
