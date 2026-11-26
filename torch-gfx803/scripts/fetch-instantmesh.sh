#!/usr/bin/env bash
# InstantMesh (TencentARC, instant-mesh-large / FlexiCubes) source + weights, no HF token.
# Usage (repo root): bash scripts/fetch-instantmesh.sh
#   third_party/InstantMesh               upstream at a pinned commit + patches/InstantMesh.patch
#   weights/InstantMesh/                  instant_mesh_large.ckpt, diffusion_pytorch_model.bin (white-background
#                                         Zero123++ UNet), dino-vitb16/ configs (the LRM encoder's weights are in the ckpt)
#   weights/zero123plus-v1.2/             Zero123++ v1.2 base without unet/*.safetensors (3.5 GB, fully replaced by
#                                         InstantMesh's UNet with load_state_dict(strict=True)), plus
#                                         zero123plus-pipeline/pipeline.py (sudo-ai's custom pipeline, provenance only:
#                                         run_instantmesh.py uses InstantMesh's own zero123plus/pipeline.py, which
#                                         pastes the RGBA input on white instead of grey to match the finetuned UNet)
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=08822c52fdc399b93ea00e4fa9e596344ed52ccc
hf() {  # hf <repo> <file> <dest dir>
  mkdir -p "$3/$(dirname "$2")"
  [ -s "$3/$2" ] || { curl -sfL -C - --retry 20 --retry-all-errors -o "$3/$2.part" "https://huggingface.co/$1/resolve/main/$2" && mv "$3/$2.part" "$3/$2"; }
}
mkdir -p third_party weights
[ -d third_party/InstantMesh ] || git clone -q https://github.com/TencentARC/InstantMesh third_party/InstantMesh
git -C third_party/InstantMesh checkout -q "$COMMIT"
if git -C third_party/InstantMesh apply --check ../../patches/InstantMesh.patch 2>/dev/null; then
  git -C third_party/InstantMesh apply ../../patches/InstantMesh.patch
else
  git -C third_party/InstantMesh apply --reverse --check ../../patches/InstantMesh.patch  # already applied
fi
for f in instant_mesh_large.ckpt diffusion_pytorch_model.bin; do hf TencentARC/InstantMesh $f weights/InstantMesh; done
for f in config.json preprocessor_config.json; do hf facebook/dino-vitb16 $f weights/InstantMesh/dino-vitb16; done
for f in model_index.json scheduler/scheduler_config.json feature_extractor_clip/preprocessor_config.json \
  feature_extractor_vae/preprocessor_config.json text_encoder/config.json text_encoder/model.safetensors \
  tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json \
  unet/config.json vae/config.json vae/diffusion_pytorch_model.safetensors vision_encoder/config.json \
  vision_encoder/model.safetensors; do hf sudo-ai/zero123plus-v1.2 $f weights/zero123plus-v1.2; done
hf sudo-ai/zero123plus-pipeline pipeline.py weights/zero123plus-v1.2/zero123plus-pipeline
# LFS sha256 from the Hugging Face tree API (lfs.oid).
sha256sum -c - <<'EOF'
329f7aae9b583fd7c1b27d0221463db7b808a03c48a1f7aa26649af6a03b91a1  weights/InstantMesh/instant_mesh_large.ckpt
9d78d78421d1feb6871d13e13e86ed8099628648d7d9c51ffca9015b7d5fa3c4  weights/InstantMesh/diffusion_pytorch_model.bin
bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f  weights/zero123plus-v1.2/text_encoder/model.safetensors
3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a  weights/zero123plus-v1.2/vae/diffusion_pytorch_model.safetensors
ae616c24393dd1854372b0639e5541666f7521cbe219669255e865cb7f89466a  weights/zero123plus-v1.2/vision_encoder/model.safetensors
EOF
echo FETCH_INSTANTMESH_OK
