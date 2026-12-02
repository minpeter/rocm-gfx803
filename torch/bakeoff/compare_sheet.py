"""Comparison sheet (1600 px wide) from the bake-off folder.

  uv run --with pillow python bakeoff/compare_sheet.py <out_dir> <name>:<label>...
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
)
FONT_BOLD_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
)
WIDTH, LEFT, LABEL, THUMB = 1600, 260, 300, 260
ROWS = [
    ('idol_tsdf', 'A  Idol -> TSDF Mesh'),
    ('idol_poisson', "A' Idol -> Poisson (ref)"),
    ('triposr', 'B  TripoSR'),
    ('trellis_vulkan', 'C  TRELLIS.2 q4 (Vulkan)'),
    ('trellis_hip', "C' TRELLIS.2 q4 (HIP)"),
    ('triposg', 'D  TripoSG (ROCm 7)'),
    ('hunyuan_shape', 'E  Hunyuan3D-2.1 Shape'),
    ('hunyuan', "E' Hunyuan3D-2.1 PBR Texture"),
]
BACKGROUND = (238, 238, 238)


def font(size, bold=False):
    for path in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES) + FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def thumb(path, size):
    image = Image.open(path).convert('RGBA')
    canvas = Image.new('RGBA', image.size, BACKGROUND + (255,))
    canvas.alpha_composite(image)
    return canvas.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)


def main(out_dir, objects):
    metrics = json.load(open(os.path.join(out_dir, 'metrics.json')))
    header = 70
    rows = {item.split(':', 1)[0]: [r for r in ROWS if r[0] in metrics[item.split(':', 1)[0]]] for item in objects}
    height = header + sum(40 + max(THUMB * len(r), LEFT + 40) for r in rows.values()) + 40
    sheet = Image.new('RGB', (WIDTH, height), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 18), 'RX 570 (gfx803) Local Image-to-3D Comparison (All Local GPU)', fill='black',
              font=font(30, True))
    top = header
    for item in objects:
        name, label = item.split(':', 1)
        folder = os.path.join(out_dir, name)
        draw.rectangle([0, top, WIDTH, top + 34], fill=(40, 40, 40))
        draw.text((14, top + 5), label, fill='white', font=font(22, True))
        for k, angle in enumerate(('Front (Input View)', '90°', '180°', '270°')):
            draw.text((LEFT + LABEL + k * THUMB + 8, top + 8), angle, fill=(220, 220, 220), font=font(17))
        top += 40
        crop = Image.open(os.path.join(folder, 'input.png')).convert('RGBA')
        crop.thumbnail((LEFT - 20, LEFT - 20))
        canvas = Image.new('RGBA', (LEFT - 20, LEFT - 20), BACKGROUND + (255,))
        canvas.alpha_composite(crop, ((canvas.width - crop.width) // 2, (canvas.height - crop.height) // 2))
        sheet.paste(canvas.convert('RGB'), (10, top + 10))
        draw.text((14, top + LEFT), 'Input crop (bg removed)', fill='black', font=font(17))
        for r, (mesh, row_label) in enumerate(rows[name]):
            y = top + r * THUMB
            m = metrics[name][mesh]
            draw.text((LEFT + 8, y + 14), row_label, fill='black', font=font(19, True))
            lines = [f"Time {m['seconds_total']}s (model {m['seconds_model']}s)",
                     f"Triangles {m['triangles']:,}",
                     f"Watertight: {'Yes' if m['watertight'] else 'No'}",
                     f"Silhouette IoU (best view) {m['iou_best']:.2f}",
                     f"Peak VRAM {m['peak_vram_gb']} GB"]
            for i, line in enumerate(lines):
                draw.text((LEFT + 8, y + 50 + i * 26), line, fill=(50, 50, 50), font=font(17))
            for k, angle in enumerate((0, 90, 180, 270)):
                path = os.path.join(folder, 'renders', f'{mesh}_{angle:03d}.png')
                sheet.paste(thumb(path, THUMB - 6), (LEFT + LABEL + k * THUMB, y + 3))
        top += max(THUMB * len(rows[name]), LEFT + 40)
    draw.text((20, sheet.height - 30), 'Same crop, lighting, and camera (20° elevation), Blender Cycles. IoU: best box-aligned silhouette match over 72 views.',
              fill=(90, 90, 90), font=font(16))
    sheet.save(os.path.join(out_dir, 'compare.png'))
    print(sheet.size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
