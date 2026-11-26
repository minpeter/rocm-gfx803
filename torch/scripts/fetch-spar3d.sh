#!/usr/bin/env bash
# SPAR3D (Stability AI, Stable Point-Aware 3D) source + weights without an HF token.
#   scripts/fetch-spar3d.sh            clone upstream at the pinned commit, apply patches/stable-point-aware-3d.patch,
#                                      download the weights into weights/stable-point-aware-3d (curl resume) and check them
#   scripts/fetch-spar3d.sh source     source only (llm-lab gets the weights by rsync from the workstation)
#   scripts/rocm-chroot 10 bash scripts/fetch-spar3d.sh venv .venv-spar3d
#                                      the ROCm 10.1 venv (setup-env.sh pattern); probes no GPU, runs no model code
# stabilityai/stable-point-aware-3d is gated; the ModelScope mirror AI-ModelScope/stable-point-aware-3d carries the same
# files. Provenance against the gated repo: HF's tree API still exposes the git blob ids, so config.yaml is compared by
# `git hash-object`, and model.safetensors by hashing the LFS pointer rebuilt from our sha256 (it must equal HF's blob id).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
alphaclip_commit=ef9262bc539728bf8ef2dfe9c402ae12bbfcd9ff
if [ "${1:-}" = venv ]; then
  venv="$here/${2:-.venv-spar3d}"
  py="$venv/bin/python"
  [ -x "$py" ] || uv venv --allow-existing --python /opt/venv/bin/python "$venv"
  echo /opt/venv/lib/python3.12/site-packages > "$venv/lib/python3.12/site-packages/rootfs-torch.pth"
  # Upstream requirements.txt pins, except numpy (the rootfs torch's) and transformers: the vendored dinov2.py imports
  # transformers.pytorch_utils.find_pruneable_heads_and_indices, gone in 5.x (the rootfs has 5.19), so 4.46.3 as in
  # .venv-sf3d (same vendored file).
  uv pip install --python "$py" -c /opt/pip-constraints.txt numpy==2.3.5 einops==0.8.2 jaxtyping==0.2.31 omegaconf==2.3.0 \
    trimesh==4.4.1 loralib==0.1.2 transformers==4.46.3 huggingface_hub==0.23.4 tokenizers==0.20.3 safetensors==0.8.0 \
    ftfy regex tqdm setuptools==80.10.2
  # AlphaCLIP (alpha_clip package only: the repository is 180 MB of demos). Its setup.py needs pkg_resources.
  src="$venv/src/AlphaCLIP"
  if [ ! -d "$src/.git" ]; then
    git clone -q --filter=blob:none --sparse --no-checkout https://github.com/SunzeY/AlphaCLIP.git "$src"
    git -C "$src" sparse-checkout set alpha_clip
  fi
  git -C "$src" checkout -q "$alphaclip_commit"
  uv pip install --python "$py" --no-deps --no-build-isolation "$src"
  # CPU builds: run_spar3d.py bakes no texture, the modules are only imported. USE_CUDA=0 + the setup.py patch keep
  # the build from initialising HIP.
  USE_CUDA=0 uv pip install --python "$py" --no-deps --no-build-isolation "$here/third_party/stable-point-aware-3d/texture_baker" \
    "$here/third_party/stable-point-aware-3d/uv_unwrapper"
  exit 0
fi
dir="$here/third_party/stable-point-aware-3d"
[ -d "$dir/.git" ] || git clone -q https://github.com/Stability-AI/stable-point-aware-3d.git "$dir"
git -C "$dir" checkout -q fdc311b16809e6a8adc2f5a3407ebb3db1a95bd1
git -C "$dir" apply --check "$here/patches/stable-point-aware-3d.patch" 2>/dev/null \
  && git -C "$dir" apply "$here/patches/stable-point-aware-3d.patch"
git -C "$dir" diff --stat
[ "${1:-}" = source ] && exit 0

weights="$here/weights/stable-point-aware-3d"
mirror=https://www.modelscope.cn/models/AI-ModelScope/stable-point-aware-3d/resolve/master
# A public HF re-upload whose LFS sha256 equals the gated file's; aria2c pulls from both, the checks below decide.
reupload=https://huggingface.co/zimengxiong/Modelr-SPAR3D/resolve/main
model_sha256=62673b63fd9dad425e74b213ffe8501262d9621d5174310ac33017747be31f58
model_size=7326949440
mkdir -p "$weights"
curl -fL --retry 20 --retry-all-errors -o "$weights/config.yaml" "$mirror/config.yaml"
# SPAR3D's two DINOv2 encoders are built from this config only (patched image.py); their weights are in
# model.safetensors. Public repo; blob id from https://huggingface.co/api/models/facebook/dinov2-large/tree/main.
mkdir -p "$weights/dinov2-large"
curl -fL --retry 20 --retry-all-errors -o "$weights/dinov2-large/config.json" \
  https://huggingface.co/facebook/dinov2-large/resolve/main/config.json
dinov2_oid=$(git hash-object "$weights/dinov2-large/config.json")
[ "$dinov2_oid" = 5def28dd2a0ecb2561a4649703f13c4dc595ee95 ] || { echo "dinov2 config blob $dinov2_oid != HF" >&2; exit 1; }
# One ModelScope connection gives ~1 MB/s (3.5 h for 7.3 GB); aria2c splits it into ranges. Both resume.
if [ "$(stat -c %s "$weights/model.safetensors" 2>/dev/null)" = "$model_size" ] && \
   [ ! -e "$weights/model.safetensors.aria2" ]; then
  echo "model.safetensors complete, checking it"
elif command -v aria2c > /dev/null; then
  aria2c -q -c -x 16 -s 32 -k 32M --max-tries=0 --retry-wait=5 --uri-selector=adaptive -d "$weights" \
    -o model.safetensors "$mirror/model.safetensors" "$reupload/model.safetensors"
else
  curl -fL --retry 20 --retry-all-errors -C - -o "$weights/model.safetensors" "$mirror/model.safetensors"
fi
# Blob ids of https://huggingface.co/api/models/stabilityai/stable-point-aware-3d/tree/main (gated repo, public tree).
config_oid=$(git hash-object "$weights/config.yaml")
[ "$config_oid" = 691b7b50f13599b03ea5eaaa5fdc01316c31bbf5 ] || { echo "config.yaml blob $config_oid != HF" >&2; exit 1; }
sha=$(sha256sum "$weights/model.safetensors" | cut -d' ' -f1)
[ "$sha" = "$model_sha256" ] || { echo "model.safetensors sha256 $sha != mirror listing" >&2; exit 1; }
pointer_oid=$(printf 'version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %s\n' "$sha" "$model_size" \
  | git hash-object --stdin)
[ "$pointer_oid" = ea240489f22a2bc59f55a93eecae2489de0b4344 ] || { echo "LFS pointer blob $pointer_oid != HF" >&2; exit 1; }
echo "config.yaml blob $config_oid == HF; model.safetensors sha256 $sha, LFS pointer blob $pointer_oid == HF"
