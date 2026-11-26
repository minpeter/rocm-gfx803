"""Per-frame keyboard metrics: cumulative in-plane rotation, hand contact, mask quality."""

import json

import cv2
import numpy as np

data = np.load("masks.npz")
shape = tuple(data["shape"])
masks = np.unpackbits(data["masks"], axis=-1)[..., : shape[-1]].astype(bool).reshape(shape)
paths = [str(p) for p in data["paths"]]
n = len(paths)

orb = cv2.ORB_create(4000)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

rows = []
prev = None
angle = 0.0
for i, path in enumerate(paths):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    kb = masks[i, 0].astype(np.uint8)
    hand = masks[i, 1].astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(kb)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        kb = (labels == largest).astype(np.uint8)
    area = int(kb.sum())
    contours, _ = cv2.findContours(kb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = cv2.contourArea(cv2.convexHull(contours[0])) if contours else 1
    solidity = area / max(hull_area, 1)
    contact = int((cv2.dilate(hand, k5) & kb).sum())
    ys, xs = np.nonzero(kb)
    cx, cy = float(xs.mean()), float(ys.mean())
    edge = bool(xs.min() < 4 or ys.min() < 4 or xs.max() > kb.shape[1] - 5 or ys.max() > kb.shape[0] - 5)

    erode = cv2.erode(kb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    kp, des = orb.detectAndCompute(img, erode * 255)
    step = None
    if prev is not None and des is not None and prev[1] is not None:
        matches = matcher.match(prev[1], des)
        if len(matches) >= 12:
            src = np.float32([prev[0][m.queryIdx].pt for m in matches])
            dst = np.float32([kp[m.trainIdx].pt for m in matches])
            M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
            if M is not None:
                step = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                angle += step
    prev = (kp, des)
    rows.append(
        dict(i=i, path=path, angle=angle, step=step, area=area, solidity=solidity, contact=contact, cx=cx, cy=cy, edge=edge)
    )

json.dump(rows, open("metrics.json", "w"), indent=1)
for r in rows[::10]:
    print(r["i"], f"{r['angle']:8.1f}", r["step"] and f"{r['step']:6.2f}", r["area"], f"{r['solidity']:.3f}", r["contact"], r["edge"])
print("total", rows[-1]["angle"])

# Overlay sheet: keyboard red, hand blue.
tiles = []
for r in rows[::6]:
    img = cv2.imread(r["path"])
    over = img.copy()
    over[masks[r["i"], 0]] = (0, 0, 255)
    over[masks[r["i"], 1]] = (255, 0, 0)
    img = cv2.addWeighted(img, 0.55, over, 0.45, 0)
    img = cv2.resize(img, (384, 216))
    cv2.putText(img, f"{r['i']} {r['angle']:.0f} c{r['contact']}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    tiles.append(img)
while len(tiles) % 6:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[j : j + 6]) for j in range(0, len(tiles), 6)])
cv2.imwrite("overlay.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
