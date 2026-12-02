"""Comparison sheets for the ROCm 10.1 bake-off, from bakeoff/rocm10.py's metrics.json.

  uv run --with pillow python bakeoff/render_comparison_sheet_rocm10.py <out_dir> <name>...
  -> compare_<name>.png (every model x 4 clay angles), overview.png (every model x object, front view) and,
     when cpu_vs_gpu.json exists, cpu_vs_gpu.png (CPU fp32 reference next to the gfx803 output)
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
BACKGROUND = (238, 238, 238)
OBJECT_LABELS = {
    'microwave': 'Microwave',
    'toilet': 'Toilet',
    'fridge': 'Black Cabinet / Mini Fridge',
    'character': 'Character Avatar',
}
ANGLES = (0, 90, 180, 270)


def font(size, bold=False):
    for path in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES) + FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def thumb(path, size):
    canvas = Image.new('RGBA', (size, size), BACKGROUND + (255,))
    if os.path.exists(path):
        image = Image.open(path).convert('RGBA')
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas.alpha_composite(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas.convert('RGB')


def wrap(draw, text, width, face):
    lines, line = [], ''
    for word in text.split(' '):
        candidate = f'{line} {word}'.strip()
        if draw.textlength(candidate, font=face) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def summary(entry):
    if 'faces_clean' not in entry:
        if 'failure' not in entry:
            return ['Pending']
        return [f"Failed: {entry['failure'].get('reason', 'no output')}"]
    vram = '-' if entry['peak_vram_gb'] is None else f"{entry['peak_vram_gb']} GB"
    return [f"Time {entry['seconds']:,.0f}s · VRAM {vram}",
            f"Faces {entry['faces_clean']:,} · Parts {entry['components_raw']} ({entry['components_clean']} clean)",
            f"Watertight {'Yes' if entry['watertight_clean'] else 'No'} · IoU {entry['iou_best']:.2f}"]


def has_cell(entry):
    return 'faces_clean' in entry or 'failure' in entry


def per_object(out_dir, name, results):
    left, label, size = 250, 360, 260
    rows = [(key, entry) for key, entry in results.items() if has_cell(entry)]
    sheet = Image.new('RGB', (left + label + size * 4, 100 + size * len(rows) + 40), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), f"RX 570 (gfx803) · ROCm 10.1 Image-to-3D Comparison — {OBJECT_LABELS.get(name, name)}",
              fill='black', font=font(28, True))
    for k, angle in enumerate(('Front (Input View)', '90°', '180°', '270°')):
        draw.text((left + label + k * size + 8, 64), angle, fill=(90, 90, 90), font=font(17))
    sheet.paste(thumb(os.path.join(out_dir, name, 'input.png'), left - 20), (10, 100))
    draw.text((14, 100 + left - 14), 'Input (bg-removed crop)', fill='black', font=font(16))
    for r, (key, entry) in enumerate(rows):
        y = 100 + r * size
        draw.line([(left, y), (sheet.width, y)], fill=(210, 210, 210))
        draw.text((left + 8, y + 12), entry['label'], fill='black', font=font(20, True))
        lines = summary(entry)
        if entry.get('quality'):
            lines += wrap(draw, f"Verdict: {entry['quality']}", label - 20, font(16))
        for i, line in enumerate(lines[:8]):
            colour = (170, 30, 30) if line.startswith('Failed') else (50, 50, 50)
            draw.text((left + 8, y + 46 + i * 24), line, fill=colour, font=font(16))
        for k, angle in enumerate(ANGLES):
            path = os.path.join(out_dir, name, 'renders', f'{key}_{angle:03d}.png')
            sheet.paste(thumb(path, size - 6), (left + label + k * size, y + 3))
    draw.text((16, sheet.height - 30), 'Same input crop · same lighting/camera (20° elev.) · clay render after floater cleanup (<0.5% faces removed), '
              'Blender Cycles CPU', fill=(90, 90, 90), font=font(15))
    path = os.path.join(out_dir, f'compare_{name}.png')
    sheet.save(path)
    print(path, sheet.size)


def overview(out_dir, names, metrics):
    label, size = 270, 300
    keys = [key for key in metrics[names[0]] if any(has_cell(metrics[name][key]) for name in names)]
    sheet = Image.new('RGB', (label + size * len(names), 70 + size + (size + 50) * len(keys) + 30), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 16), 'RX 570 (gfx803) · ROCm 10.1 — Models x Objects (Front View, Cleaned)', fill='black', font=font(26, True))
    for c, name in enumerate(names):
        x = label + c * size
        sheet.paste(thumb(os.path.join(out_dir, name, 'input.png'), size - 10), (x + 5, 70))
        draw.text((x + 10, 74), f'Input: {OBJECT_LABELS.get(name, name)}', fill='black', font=font(17, True))
    for r, key in enumerate(keys):
        y = 70 + size + r * (size + 50)
        draw.line([(0, y), (sheet.width, y)], fill=(210, 210, 210))
        draw.text((12, y + 16), metrics[names[0]][key]['label'], fill='black', font=font(20, True))
        for c, name in enumerate(names):
            entry, x = metrics[name][key], label + c * size
            sheet.paste(thumb(os.path.join(out_dir, name, 'renders', f'{key}_000.png'), size - 10), (x + 5, y + 5))
            text = summary(entry)
            draw.text((x + 8, y + size - 2), text[0], fill=(50, 50, 50) if len(text) > 1 else (170, 30, 30),
                      font=font(15))
            if len(text) > 1:
                draw.text((x + 8, y + size + 20), text[1], fill=(50, 50, 50), font=font(15))
    path = os.path.join(out_dir, 'overview.png')
    sheet.save(path)
    print(path, sheet.size)


def cpu_vs_gpu(out_dir, metrics):
    record_path = os.path.join(out_dir, 'cpu_vs_gpu.json')
    if not os.path.exists(record_path):
        return
    record = {pair: result for pair, result in json.load(open(record_path)).items() if result['name'] == 'microwave'}
    label, size = 300, 250
    sheet = Image.new('RGB', (label + size * 4, 100 + size * len(record) + 30), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), 'CPU fp32 Reference vs RX 570 (gfx803) — Same Script, Same Input', fill='black', font=font(26, True))
    for k, title in enumerate(('CPU Front', 'GPU Front', 'CPU 90°', 'GPU 90°')):
        draw.text((label + k * size + 8, 64), title, fill=(90, 90, 90), font=font(17))
    for r, (pair, result) in enumerate(record.items()):
        key, name = result['mesh'], result['name']
        note = {'check': 'GPU fed CPU intermediate/settings', 'cpu_check': 'CPU fed GPU intermediate'}.get(
            result.get('source'), 'Independent end-to-end runs')
        y = 100 + r * size
        draw.line([(0, y), (sheet.width, y)], fill=(210, 210, 210))
        draw.text((12, y + 12), f"{metrics[name][key]['label']} · {OBJECT_LABELS.get(name, name)}", fill='black',
                  font=font(19, True))
        draw.text((12, y + 222), note, fill=(120, 60, 0), font=font(15))
        lines = [f"Chamfer mean {result['chamfer_mean']:.4f}",
                 f"Same-mesh resample {result['chamfer_floor']:.4f}", f"p95 {result['chamfer_p95']:.4f}",
                 f"Parts CPU {result['cpu_raw']['components']} / GPU {result['gpu_raw']['components']}",
                 f"Faces CPU {result['cpu_raw']['faces']:,} / GPU {result['gpu_raw']['faces']:,}",
                 '(unit-cube normalized distance)']
        for i, line in enumerate(lines):
            draw.text((12, y + 46 + i * 24), line, fill=(50, 50, 50), font=font(16))
        for k, (side, angle) in enumerate((('cpu', 0), ('gpu', 0), ('cpu', 90), ('gpu', 90))):
            folder = os.path.dirname(result[f'{side}_glb'])
            sheet.paste(thumb(os.path.join(folder, 'renders', f'{key}_{angle:03d}.png'), size - 6),
                        (label + k * size, y + 3))
    path = os.path.join(out_dir, 'cpu_vs_gpu.png')
    sheet.save(path)
    print(path, sheet.size)


def main(out_dir, names):
    metrics = json.load(open(os.path.join(out_dir, 'metrics.json')))
    for name in names:
        per_object(out_dir, name, metrics[name])
    overview(out_dir, names, metrics)
    cpu_vs_gpu(out_dir, metrics)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
