"""Decode iPhone HEICs to full-res PNG (EXIF orientation applied) plus a labelled contact sheet."""

import glob
import os

import pillow_heif
from PIL import Image, ImageDraw, ImageOps

pillow_heif.register_heif_opener()
os.makedirs("photos", exist_ok=True)
thumbs = []
for path in sorted(glob.glob("heic/*.HEIC")):
    name = os.path.basename(path)[:-5]
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.save(f"photos/{name}.png")
    t = im.copy()
    t.thumbnail((300, 400))
    ImageDraw.Draw(t).text((6, 6), f"{name} {im.size[0]}x{im.size[1]}", fill=(255, 255, 0))
    thumbs.append(t)
cols = 8
w, h = 300, 400
sheet = Image.new("RGB", (cols * w, ((len(thumbs) + cols - 1) // cols) * h), (20, 20, 20))
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % cols) * w, (k // cols) * h))
sheet.save("photos-sheet.jpg", quality=85)
print(len(thumbs))
