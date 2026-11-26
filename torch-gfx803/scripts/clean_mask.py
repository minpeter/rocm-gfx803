"""Clear alpha inside boxes, then keep only the largest connected object.

  python scripts/clean_mask.py <input.png> [x0,y0,x1,y1 ...]
"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

path, *boxes = sys.argv[1:]
image = Image.open(path)
alpha = np.array(image.getchannel(3))
for box in boxes:
    x0, y0, x1, y1 = map(int, box.split(','))
    alpha[y0:y1, x0:x1] = 0
labels, count = ndimage.label(alpha > 127)
if count > 1:
    sizes = ndimage.sum(np.ones_like(labels), labels, index=range(1, count + 1))
    alpha[labels != 1 + int(np.argmax(sizes))] = 0
image.putalpha(Image.fromarray(alpha))
image.save(path)
print(path, count, 'components')
