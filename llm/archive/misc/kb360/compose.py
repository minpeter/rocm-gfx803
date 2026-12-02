"""Pick one clean frame per 10° of keyboard rotation, refine edges with BiRefNet, export a turntable sprite."""

import json
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

FRAMES = 36
COLUMNS = 6
TILE = int(sys.argv[1]) if len(sys.argv) > 1 else 480
POSTER = 960
FILL = 0.94  # keyboard diagonal as a share of the tile side

data = np.load("masks.npz")
shape = tuple(data["shape"])
masks = np.unpackbits(data["masks"], axis=-1)[..., : shape[-1]].astype(bool).reshape(shape)
rows = json.load(open("metrics.json"))
H, W = shape[-2:]


def border_pixels(mask):
    return int(mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())


# Top-down camera, keyboard turned in-plane: a clean frame rotated by a small angle is a faithful
# stand-in for any nearby angle. For each exact target angle pick the frame with no frame-edge
# clipping and the least hand contact, then rotate it by the residual so the turn steps evenly.
start = rows[0]["angle"]
step_deg = 360 / FRAMES
candidates = []
for r in rows:
    border = border_pixels(masks[r["i"], 0])
    # Above ~900 px of contact the glove hides part of the case and leaves a notch in the cutout.
    if border == 0 and r["contact"] < 900:
        candidates.append((r, (start - r["angle"]) % 360))
bins = {}
for b in range(FRAMES):
    target = b * step_deg
    best = None
    for r, turn in candidates:
        delta = (target - turn + 180) % 360 - 180
        # 290–330° only exists edge-clipped or hand-occluded in the video; borrow clean neighbours.
        if abs(delta) > 45:
            continue
        score = r["contact"] + 25 * abs(delta)
        if best is None or score < best[0]:
            best = (score, r, delta)
    bins[b] = best
missing = [b for b in range(FRAMES) if bins[b] is None]
print("missing bins", missing)
for b in range(FRAMES):
    s, r, delta = bins[b]
    print(b, r["i"], f"{delta:+.1f}", r["contact"], f"{s:.0f}")

model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()
torch.set_num_threads(16)
prep = transforms.Compose(
    [transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
)


def keyboard_only(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    filled = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(filled)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out, contours[0]


def cutout(r):
    img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
    kb, contour = keyboard_only(masks[r["i"], 0])
    (cx, cy), (w, h), _ = cv2.minAreaRect(contour)
    diag = float(np.hypot(w, h))
    side = int(diag / FILL)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    # Pad so crops near the frame edge stay square and centred.
    pad = side
    img_p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    kb_p = cv2.copyMakeBorder(kb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    crop = img_p[y0 + pad : y0 + pad + side, x0 + pad : x0 + pad + side]
    sam = kb_p[y0 + pad : y0 + pad + side, x0 + pad : x0 + pad + side].astype(np.float32)

    with torch.inference_mode():
        pred = model(prep(Image.fromarray(crop)).unsqueeze(0))[-1].sigmoid()[0, 0].numpy()
    ref = cv2.resize(pred, (side, side), interpolation=cv2.INTER_LINEAR)

    # SAM decides what is keyboard (no hand, no desk clutter); BiRefNet only shapes the boundary band.
    band = max(3, side // 160)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    inner = cv2.erode(sam, k)
    outer = cv2.dilate(sam, k)
    alpha = np.where(inner > 0, 1.0, np.where(outer > 0, ref, 0.0))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    rgba = np.dstack([crop, (np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
    return rgba


def rotate(rgba, delta):
    # cv2 angle θ gives atan2(M10, M00) = -θ, matching the tracker's sign for a +delta turn.
    side = rgba.shape[0]
    M = cv2.getRotationMatrix2D((side / 2, side / 2), delta, 1.0)
    rgb = cv2.warpAffine(rgba[..., :3], M, (side, side), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(rgba[..., 3], M, (side, side), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.dstack([rgb, a])


tiles = []
poster = None
for b in range(FRAMES):
    _, r, delta = bins[b]
    rgba = rotate(cutout(r), delta)
    if b == 0:
        poster = cv2.resize(rgba, (POSTER, POSTER), interpolation=cv2.INTER_AREA)
    tiles.append(cv2.resize(rgba, (TILE, TILE), interpolation=cv2.INTER_AREA))
    print("tile", b, flush=True)

rows_n = (FRAMES + COLUMNS - 1) // COLUMNS
sheet = np.zeros((rows_n * TILE, COLUMNS * TILE, 4), dtype=np.uint8)
for b, tile in enumerate(tiles):
    y, x = divmod(b, COLUMNS)
    sheet[y * TILE : (y + 1) * TILE, x * TILE : (x + 1) * TILE] = tile
Image.fromarray(sheet).save("spin.png")
Image.fromarray(poster).save("poster.png")
json.dump({b: bins[b][1]["i"] for b in bins}, open("picked.json", "w"))
print("done")
