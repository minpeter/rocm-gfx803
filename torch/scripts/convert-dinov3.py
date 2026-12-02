"""Convert a locally obtained Meta DINOv3 ViT-H+/16 .pth checkpoint to transformers format and check it against the
reference outputs published in transformers' convert_dinov3_vit_to_hf.py (Apache-2.0, trimmed to this one model).

Usage: python scripts/convert-dinov3.py <checkpoint.pth> <out_dir>
"""
import re
import sys
import urllib.request
from io import BytesIO

import torch
from PIL import Image
from torchvision import transforms
from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessorFast, DINOv3ViTModel

KEY_MAP = {
    r"cls_token": r"embeddings.cls_token",
    r"mask_token": r"embeddings.mask_token",
    r"storage_tokens": r"embeddings.register_tokens",
    r"patch_embed.proj": r"embeddings.patch_embeddings",
    r"periods": r"inv_freq",
    r"rope_embed": r"rope_embeddings",
    r"blocks.(\d+).attn.proj": r"layer.\1.attention.o_proj",
    r"blocks.(\d+).attn.": r"layer.\1.attention.",
    r"blocks.(\d+).ls(\d+).gamma": r"layer.\1.layer_scale\2.lambda1",
    r"blocks.(\d+).mlp.fc1": r"layer.\1.mlp.up_proj",
    r"blocks.(\d+).mlp.fc2": r"layer.\1.mlp.down_proj",
    r"blocks.(\d+).mlp": r"layer.\1.mlp",
    r"blocks.(\d+).norm": r"layer.\1.norm",
    r"w1": r"gate_proj",
    r"w2": r"up_proj",
    r"w3": r"down_proj",
}
EXPECTED_CLS = [-0.064575, -0.148866, -0.621524, 0.634878, 0.152695]
EXPECTED_PATCH = [-0.093817, 0.287407, -0.050036, 0.428043, 0.094561]


def convert(state_dict):
    for key in [k for k in state_dict if "qkv" in k]:
        q, k, v = torch.chunk(state_dict.pop(key), 3, dim=0)
        state_dict[key.replace("qkv", "q_proj")] = q
        state_dict[key.replace("qkv", "k_proj")] = k
        state_dict[key.replace("qkv", "v_proj")] = v
    old = "\n".join(state_dict)
    new = old
    for pattern, replacement in KEY_MAP.items():
        new = re.sub(pattern, replacement, new)
    out = {}
    for key, new_key in zip(old.split("\n"), new.split("\n")):
        tensor = state_dict[key]
        if "bias_mask" in key or "attn.k_proj.bias" in key or "local_cls_norm" in key or key.startswith("projectors."):
            continue
        if "inv_freq" in new_key:
            continue
        if "embeddings.mask_token" in new_key:
            tensor = tensor.unsqueeze(1)
        if new_key.startswith("layer."):
            new_key = f"model.{new_key}"
        out[new_key] = tensor
    return out


@torch.no_grad()
def main(checkpoint_path, out_dir):
    config = DINOv3ViTConfig(patch_size=16, hidden_size=1280, intermediate_size=5120, num_hidden_layers=32,
                             num_attention_heads=20, num_register_tokens=4, use_gated_mlp=True, hidden_act="silu")
    model = DINOv3ViTModel(config).eval()
    model.load_state_dict(convert(torch.load(checkpoint_path, mmap=True)), strict=True)

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = Image.open(BytesIO(urllib.request.urlopen(url, timeout=60).read())).convert("RGB")
    processor = DINOv3ViTImageProcessorFast(do_resize=True, size={"height": 224, "width": 224}, resample=2)
    reference = transforms.Compose([transforms.ToTensor(), transforms.Resize((224, 224), antialias=True),
                                    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    inputs = processor(image, return_tensors="pt")
    torch.testing.assert_close(reference(image)[None], inputs["pixel_values"], atol=1e-6, rtol=1e-6)
    output = model(**inputs)
    cls = output.pooler_output[0, :5]
    patch = output.last_hidden_state[0, config.num_register_tokens + 1, :5]
    print("cls  ", [round(x, 6) for x in cls.tolist()], "expected", EXPECTED_CLS)
    print("patch", [round(x, 6) for x in patch.tolist()], "expected", EXPECTED_PATCH)
    torch.testing.assert_close(cls, torch.tensor(EXPECTED_CLS), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(patch, torch.tensor(EXPECTED_PATCH), atol=1e-3, rtol=1e-3)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    print("saved", out_dir)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python scripts/convert-dinov3.py <checkpoint.pth> <out_dir>")
    main(sys.argv[1], sys.argv[2])
