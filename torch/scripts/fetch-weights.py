"""Download the model weights into the HF cache without any Hugging Face token.

Idol's two image encoders are gated upstream; ungated copies are used instead (see README "Weights"):
  DINOv3 ViT-H+/16: Fanqi-Lin-IR/dinov3_vith16plus, Meta's original checkpoint file (name carries the sha256 prefix
                    7c1da9a5, which the download is checked against), converted to transformers format by
                    scripts/convert-dinov3.py.
  FLUX.2-dev VAE:   kaiyuyue/FLUX.2-dev-vae, whose config.json has the same git blob id as the gated original.
"""
import hashlib
import sys

from huggingface_hub import hf_hub_download, snapshot_download

DINOV3_FILE = 'dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def main():
    print(snapshot_download('speridlabs/idol', allow_patterns=['config.json', '*.safetensors']))
    print(snapshot_download('kaiyuyue/FLUX.2-dev-vae'))
    print(snapshot_download('stabilityai/TripoSR'))
    dinov3 = hf_hub_download('Fanqi-Lin-IR/dinov3_vith16plus', DINOV3_FILE)
    digest = sha256(dinov3)
    print(dinov3, digest)
    if not digest.startswith(DINOV3_FILE.rsplit('-', 1)[1].split('.')[0]):
        sys.exit(f'DINOv3 checkpoint sha256 {digest} does not match the prefix in its file name')


if __name__ == '__main__':
    main()
