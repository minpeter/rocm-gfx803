"""Recover the full translucent case outline that BiRefNet drops on the black desk.

Case PETG and keycaps are light; the desk is black. Light pixels, closed over the honeycomb holes, and
connected to the BiRefNet keyboard blob give the case slab; its convex hull is the case outline.
Inside the hull alpha = max(BiRefNet, lightness ramp), so honeycomb holes turn transparent.
"""

import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

os.makedirs("pfinal", exist_ok=True)
tiles = []
for path in sorted(glob.glob("palpha/*.png")):
    name = os.path.basename(path)[:-4]
    img = cv2.cvtColor(cv2.imread(f"photos/{name}.png"), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    pred = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    keys = (pred > 0.5).astype(np.uint8)
    light = (L > 95).astype(np.uint8)
    light[: int(0.2 * H)] = 0
    k = max(15, W // 120)
    slab = cv2.morphologyEx(light | keys, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    slab = cv2.morphologyEx(slab, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(slab)
    ids = set(np.unique(labels[keys > 0])) - {0}
    case = np.isin(labels, list(ids)).astype(np.uint8)
    hull = np.zeros_like(case)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(case)), 1)
    hull = cv2.erode(hull, np.ones((3, 3), np.uint8))
    ramp = np.clip((L - 60) / 50, 0, 1)
    alpha = np.maximum(pred, ramp) * hull
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    cv2.imwrite(f"pfinal/{name}.png", (alpha * 255).astype(np.uint8))
    t = cv2.resize(img, (W // 14, H // 14)).astype(np.float32)
    a = cv2.resize(alpha, (W // 14, H // 14))[..., None]
    comp = Image.fromarray((t * a + np.array([255, 0, 255]) * (1 - a)).astype(np.uint8))
    ImageDraw.Draw(comp).text((5, 5), name, fill=(0, 0, 0))
    tiles.append(comp)
    print(name, int(case.sum() / max(keys.sum(), 1) * 100), flush=True)

cols = 8
w, h = tiles[0].size
sheet = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * w, (i // cols) * h))
sheet.save("pfinal-sheet.jpg", quality=85)
