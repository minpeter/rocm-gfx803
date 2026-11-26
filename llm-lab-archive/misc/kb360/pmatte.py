"""BiRefNet_HR matte for each full-res photo; keep the keyboard blob; cache alpha + review sheet."""

import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

torch.set_num_threads(16)
model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_HR", trust_remote_code=True).float().eval()
SIZE = 2048
prep = transforms.Compose(
    [transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
)
os.makedirs("palpha", exist_ok=True)

tiles = []
for path in sorted(glob.glob("photos/*.png")):
    name = os.path.basename(path)[:-4]
    im = Image.open(path).convert("RGB")
    W, H = im.size
    if W < 1000:
        continue
    out = f"palpha/{name}.png"
    if not os.path.exists(out):
        with torch.inference_mode():
            pred = model(prep(im).unsqueeze(0))[-1].sigmoid()[0, 0].numpy()
        pred = cv2.resize(pred, (W, H), interpolation=cv2.INTER_CUBIC)
        # Keyboard = largest solid blob below the laptop (top ~20% of the shot).
        solid = (pred > 0.5).astype(np.uint8)
        solid[: int(0.2 * H)] = 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
        keep = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        region = cv2.dilate(keep.astype(np.uint8), np.ones((61, 61), np.uint8))
        alpha = np.clip(pred, 0, 1) * region
        cv2.imwrite(out, (alpha * 255).astype(np.uint8))
        print(name, flush=True)
    alpha = cv2.imread(out, cv2.IMREAD_GRAYSCALE)
    t = np.array(im.resize((W // 14, H // 14)), np.float32)
    a = cv2.resize(alpha, (W // 14, H // 14))[..., None] / 255
    comp = Image.fromarray((t * a + np.array([255, 0, 255]) * (1 - a)).astype(np.uint8))
    ImageDraw.Draw(comp).text((5, 5), name, fill=(0, 0, 0))
    tiles.append(comp)

cols = 8
w, h = tiles[0].size
sheet = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h))
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % cols) * w, (k // cols) * h))
sheet.save("palpha-sheet.jpg", quality=85)
