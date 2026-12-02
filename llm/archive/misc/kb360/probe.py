"""Compare keyboard alpha sources on one frame: SAM raw, BiRefNet, and the combined matte."""

import json
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

idx = int(sys.argv[1])
data = np.load("masks.npz")
shape = tuple(data["shape"])
masks = np.unpackbits(data["masks"], axis=-1)[..., : shape[-1]].astype(bool).reshape(shape)
rows = json.load(open("metrics.json"))
img = cv2.cvtColor(cv2.imread(rows[idx]["path"]), cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]
sam = masks[idx, 0].astype(np.uint8)

torch.set_num_threads(16)
model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()
prep = transforms.Compose(
    [transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
)
with torch.inference_mode():
    pred = model(prep(Image.fromarray(img)).unsqueeze(0))[-1].sigmoid()[0, 0].numpy()
pred = cv2.resize(pred, (W, H))

count, labels, stats, _ = cv2.connectedComponentsWithStats(sam)
largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
sam = (labels == largest).astype(np.uint8)
contours, _ = cv2.findContours(sam, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
region = np.zeros_like(sam)
cv2.drawContours(region, contours, -1, 1, thickness=cv2.FILLED)
region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
combined = pred * region

bg = np.full_like(img, (40, 40, 40))
tiles = []
for a in (sam.astype(np.float32), pred, combined):
    a3 = a[..., None]
    tiles.append((img * a3 + bg * (1 - a3)).astype(np.uint8))
sheet = np.vstack(tiles)
cv2.imwrite(f"probe-{idx}.jpg", cv2.cvtColor(cv2.resize(sheet, (960, 1620)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
crop = (slice(int(H * 0.55), int(H * 0.85)), slice(int(W * 0.3), int(W * 0.6)))
zoom = np.hstack([t[crop] for t in tiles])
cv2.imwrite(f"probe-zoom-{idx}.jpg", cv2.cvtColor(zoom, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
np.save(f"pred-{idx}.npy", pred.astype(np.float16))
