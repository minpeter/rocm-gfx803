"""SAM2.1 keyboard mask for every full-res photo (box prompt over the desk area), plus a review sheet."""

import glob
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Sam2Model, Sam2Processor

torch.set_num_threads(16)
model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").eval()
proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
os.makedirs("pmask", exist_ok=True)

tiles = []
for path in sorted(glob.glob("photos/*.png")):
    name = os.path.basename(path)[:-4]
    im = Image.open(path).convert("RGB")
    W, H = im.size
    if W < 1000:
        print(name, "skip low-res", W, H)
        continue
    box = [0.02 * W, 0.27 * H, 0.98 * W, 0.86 * H]
    inputs = proc(images=im, input_boxes=[[box]], return_tensors="pt")
    with torch.inference_mode():
        out = model(**inputs, multimask_output=True)
    masks = proc.post_process_masks(out.pred_masks, inputs["original_sizes"])[0][0]  # (3, H, W)
    scores = out.iou_scores[0, 0]
    best = int(torch.argmax(scores))
    m = masks[best].numpy().astype(np.uint8) * 255
    Image.fromarray(m).save(f"pmask/{name}.png")
    print(name, [round(float(s), 3) for s in scores], best, flush=True)
    t = im.resize((W // 14, H // 14))
    ov = Image.new("RGB", t.size, (255, 0, 0))
    t = Image.composite(Image.blend(t, ov, 0.45), t, Image.fromarray(m).resize(t.size))
    ImageDraw.Draw(t).text((5, 5), name, fill=(255, 255, 0))
    tiles.append(t)

cols = 8
w, h = tiles[0].size
sheet = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h))
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % cols) * w, (k // cols) * h))
sheet.save("pmask-sheet.jpg", quality=85)
