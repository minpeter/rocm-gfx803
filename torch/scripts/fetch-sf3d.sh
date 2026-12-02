#!/usr/bin/env bash
# Fetch Stable Fast 3D (Stability AI): pinned source into third_party/stable-fast-3d (with patches/stable-fast-3d.patch)
# and weights into weights/stable-fast-3d from the official Hugging Face repository.
#   HF_TOKEN=<token> scripts/fetch-sf3d.sh
# stabilityai/stable-fast-3d on Hugging Face is gated: accept the license at
# https://huggingface.co/stabilityai/stable-fast-3d and authenticate via `huggingface-cli login` or HF_TOKEN.
# SF3D's DINOv2 (facebook/dinov2-large) is built from its config only (weights come from model.safetensors);
# that config is public on HF and is downloaded here so the run needs no network.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
commit=ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
src="$here/third_party/stable-fast-3d"
if [ ! -d "$src/.git" ]; then
  git clone -q https://github.com/Stability-AI/stable-fast-3d "$src"
  git -C "$src" checkout -q "$commit"
  git -C "$src" apply "$here/patches/stable-fast-3d.patch"
fi

token="${HF_TOKEN:-}"
if [ -z "$token" ] && [ -f "${HF_HOME:-$HOME/.cache/huggingface}/token" ]; then
  token="$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")"
fi
if [ -z "$token" ]; then
  echo "HF_TOKEN not set (and no cached token found). Accept the license at https://huggingface.co/stabilityai/stable-fast-3d and run 'huggingface-cli login' or set HF_TOKEN." >&2
  exit 1
fi

weights="$here/weights/stable-fast-3d"
upstream="https://huggingface.co/stabilityai/stable-fast-3d/resolve/main"
mkdir -p "$weights/dinov2-large"
fetch() {  # url dest bytes: resume unless already complete
  [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] || \
    curl -fL --retry 20 --retry-all-errors -C - -H "Authorization: Bearer $token" -o "$2" "$1"
}
fetch "$upstream/config.yaml" "$weights/config.yaml" 2405
fetch "$upstream/model.safetensors" "$weights/model.safetensors" 4024289892
[ -s "$weights/dinov2-large/config.json" ] || curl -fL --retry 5 -o "$weights/dinov2-large/config.json" \
  https://huggingface.co/facebook/dinov2-large/resolve/main/config.json

sha=$(sha256sum "$weights/model.safetensors" | cut -d' ' -f1)
size=$(stat -c %s "$weights/model.safetensors")
[ "$sha" = a3416e1cf654e7d4f5e75f116cec2c3f0a14501a77d30c2f6068bbda178de388 ] || { echo "sha256 mismatch: $sha" >&2; exit 1; }
pointer_oid=$(printf 'version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %s\n' "$sha" "$size" | git hash-object --stdin)
config_oid=$(git hash-object "$weights/config.yaml")
[ "$pointer_oid" = d4d83a9c711ace2e5adccf27c7c5e386725acfe2 ] || { echo "LFS pointer oid mismatch: $pointer_oid" >&2; exit 1; }
[ "$config_oid" = 4a44aec5e6af76975afcaedae7e888b96412c832 ] || { echo "config.yaml oid mismatch: $config_oid" >&2; exit 1; }
echo "model.safetensors sha256 $sha, HF LFS pointer oid $pointer_oid OK; config.yaml oid $config_oid OK"
