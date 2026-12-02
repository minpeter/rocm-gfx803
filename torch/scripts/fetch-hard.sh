#!/usr/bin/env bash
# Hard-tier sources and weights (no HF token): trellis.cpp + TRELLIS.2 q4 GGUF, TripoSG, Hunyuan3D-2.1.
# Usage (from torch/ directory): bash scripts/fetch-hard.sh
set -euo pipefail
cd "$(dirname "$0")/.."
hf() {  # hf <repo> <file> <dest dir>
  mkdir -p "$3/$(dirname "$2")"
  [ -s "$3/$2" ] || { curl -sfL -C - --retry 20 --retry-all-errors -o "$3/$2.part" "https://huggingface.co/$1/resolve/main/$2" && mv "$3/$2.part" "$3/$2"; }
}
apply_patch() {  # apply_patch <git dir> <patch>: applies once, passes if already applied, fails on drift
  if git -C "$1" apply --check "$2" 2>/dev/null; then
    git -C "$1" apply "$2" && echo "applied $(basename "$2")"
  elif git -C "$1" apply --reverse --check "$2" 2>/dev/null; then
    echo "already applied $(basename "$2")"
  else
    echo "DRIFT: $(basename "$2") neither applies nor reverses cleanly in $1" >&2
    return 1
  fi
}
mkdir -p third_party weights
cd third_party
[ -d trellis.cpp ] || git clone -q --recursive https://github.com/pwilkin/trellis.cpp
[ -d TripoSG ] || git clone -q https://github.com/VAST-AI-Research/TripoSG
git -C TripoSG checkout -q fc5c409
apply_patch TripoSG ../../patches/TripoSG.patch
apply_patch TripoSG ../../patches/TripoSG-indexput-B.patch
[ -d Hunyuan3D-2.1 ] || git clone -q https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
apply_patch Hunyuan3D-2.1 ../../patches/Hunyuan3D-2.1/hierarchical-float-queries.patch
apply_patch Hunyuan3D-2.1 ../../patches/Hunyuan3D-2.1/hierarchical-max-dilate.patch
mkdir -p trellis-vulkan && [ -x trellis-vulkan/trellis-cli ] || curl -sfL https://github.com/pwilkin/trellis.cpp/releases/download/v0.8.1/trellis-vulkan-linux-x64.tar.gz | tar -xz -C trellis-vulkan --strip-components=1 || curl -sfL https://github.com/pwilkin/trellis.cpp/releases/download/v0.8.1/trellis-vulkan-linux-x64.tar.gz | tar -xz -C trellis-vulkan
cd ../weights
for f in birefnet dinov3 shape_dec shape_flow_1024 shape_flow_512 ss_dec ss_flow tex_dec tex_flow_1024 tex_flow_512; do hf ilintar/trellis2-gguf q4/$f.gguf trellis2-gguf; done
for f in model_index.json scheduler/scheduler_config.json transformer/config.json transformer/diffusion_pytorch_model.safetensors vae/config.json vae/diffusion_pytorch_model.safetensors image_encoder_dinov2/config.json image_encoder_dinov2/model.safetensors feature_extractor_dinov2/preprocessor_config.json; do hf VAST-AI/TripoSG $f TripoSG; done
for f in hunyuan3d-dit-v2-1/config.yaml hunyuan3d-dit-v2-1/model.fp16.ckpt hunyuan3d-vae-v2-1/config.yaml hunyuan3d-vae-v2-1/model.fp16.ckpt; do hf tencent/Hunyuan3D-2.1 $f Hunyuan3D-2.1; done
for f in model_index.json scheduler/scheduler_config.json feature_extractor/preprocessor_config.json image_encoder/config.json image_encoder/model.safetensors text_encoder/config.json text_encoder/pytorch_model.bin tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json unet/attn_processor.py unet/config.json unet/diffusion_pytorch_model.bin unet/model.py unet/modules.py vae/config.json vae/diffusion_pytorch_model.bin; do hf tencent/Hunyuan3D-2.1 hunyuan3d-paintpbr-v2-1/$f Hunyuan3D-2.1; done
# Hunyuan3D-2.1 paint: DINOv2-giant image encoder and the RealESRGAN x4 upscaler (both public).
for f in config.json model.safetensors preprocessor_config.json; do hf facebook/dinov2-giant $f dinov2-giant; done
[ -s RealESRGAN_x4plus.pth ] || curl -sfL -o RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
echo FETCH_HARD_OK
