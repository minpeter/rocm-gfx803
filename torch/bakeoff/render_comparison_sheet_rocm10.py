"""Comparison sheets for the ROCm 10.1 bake-off (Korean labels), from bakeoff/rocm10.py's metrics.json.

  uv run --with pillow python bakeoff/render_comparison_sheet_rocm10.py <out_dir> <name>...
  -> compare_<name>.png (every model x 4 clay angles), overview.png (every model x object, front view) and,
     when cpu_vs_gpu.json exists, cpu_vs_gpu.png (CPU fp32 reference next to the gfx803 output)
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
FONT_BOLD = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
BACKGROUND = (238, 238, 238)
OBJECT_LABELS = {'microwave': '전자레인지', 'toilet': '변기', 'fridge': '검은 수납장/미니 냉장고',
                 'character': '캐릭터(따까리 아바타)'}
ANGLES = (0, 90, 180, 270)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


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
            return ['결과 대기 중']
        return [f"실패: {entry['failure'].get('reason', '출력 없음')}"]
    vram = '-' if entry['peak_vram_gb'] is None else f"{entry['peak_vram_gb']}GB"
    return [f"시간 {entry['seconds']:,.0f}초 · VRAM {vram}",
            f"면 {entry['faces_clean']:,}개 · 조각 {entry['components_raw']}개(정리 후 {entry['components_clean']}개)",
            f"닫힘 {'예' if entry['watertight_clean'] else '아니오'} · 실루엣 IoU {entry['iou_best']:.2f}"]


def has_cell(entry):
    return 'faces_clean' in entry or 'failure' in entry


def per_object(out_dir, name, results):
    left, label, size = 250, 360, 260
    rows = [(key, entry) for key, entry in results.items() if has_cell(entry)]
    sheet = Image.new('RGB', (left + label + size * 4, 100 + size * len(rows) + 40), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), f"RX 570(gfx803) · ROCm 10.1 이미지→3D 비교 — {OBJECT_LABELS.get(name, name)}",
              fill='black', font=font(28, True))
    for k, angle in enumerate(('정면(입력 방향)', '90°', '180°', '270°')):
        draw.text((left + label + k * size + 8, 64), angle, fill=(90, 90, 90), font=font(17))
    sheet.paste(thumb(os.path.join(out_dir, name, 'input.png'), left - 20), (10, 100))
    draw.text((14, 100 + left - 14), '입력(배경 제거 크롭)', fill='black', font=font(16))
    for r, (key, entry) in enumerate(rows):
        y = 100 + r * size
        draw.line([(left, y), (sheet.width, y)], fill=(210, 210, 210))
        draw.text((left + 8, y + 12), entry['label'], fill='black', font=font(20, True))
        lines = summary(entry)
        if entry.get('quality'):
            lines += wrap(draw, f"판정: {entry['quality']}", label - 20, font(16))
        for i, line in enumerate(lines[:8]):
            colour = (170, 30, 30) if line.startswith('실패') else (50, 50, 50)
            draw.text((left + 8, y + 46 + i * 24), line, fill=colour, font=font(16))
        for k, angle in enumerate(ANGLES):
            path = os.path.join(out_dir, name, 'renders', f'{key}_{angle:03d}.png')
            sheet.paste(thumb(path, size - 6), (left + label + k * size, y + 3))
    draw.text((16, sheet.height - 30), '같은 입력 크롭 · 같은 조명/카메라(고도 20°) · 조각 정리(면 0.5% 미만 덩어리 제거) 뒤 회색 점토 렌더, '
              'Blender Cycles CPU', fill=(90, 90, 90), font=font(15))
    path = os.path.join(out_dir, f'compare_{name}.png')
    sheet.save(path)
    print(path, sheet.size)


def overview(out_dir, names, metrics):
    label, size = 270, 300
    keys = [key for key in metrics[names[0]] if any(has_cell(metrics[name][key]) for name in names)]
    sheet = Image.new('RGB', (label + size * len(names), 70 + size + (size + 50) * len(keys) + 30), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 16), 'RX 570(gfx803) · ROCm 10.1 — 모델 × 물체 (정면, 조각 정리 뒤)', fill='black', font=font(26, True))
    for c, name in enumerate(names):
        x = label + c * size
        sheet.paste(thumb(os.path.join(out_dir, name, 'input.png'), size - 10), (x + 5, 70))
        draw.text((x + 10, 74), f'입력: {OBJECT_LABELS.get(name, name)}', fill='black', font=font(17, True))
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
    draw.text((16, 14), 'CPU fp32 기준 vs RX 570(gfx803) — 같은 스크립트, 같은 입력', fill='black', font=font(26, True))
    for k, title in enumerate(('CPU 정면', 'GPU 정면', 'CPU 90°', 'GPU 90°')):
        draw.text((label + k * size + 8, 64), title, fill=(90, 90, 90), font=font(17))
    for r, (pair, result) in enumerate(record.items()):
        key, name = result['mesh'], result['name']
        note = {'check': 'GPU에 CPU와 같은 중간 입력/설정', 'cpu_check': 'CPU에 GPU와 같은 중간 입력'}.get(
            result.get('source'), '각자 처음부터 생성')
        y = 100 + r * size
        draw.line([(0, y), (sheet.width, y)], fill=(210, 210, 210))
        draw.text((12, y + 12), f"{metrics[name][key]['label']} · {OBJECT_LABELS.get(name, name)}", fill='black',
                  font=font(19, True))
        draw.text((12, y + 222), note, fill=(120, 60, 0), font=font(15))
        lines = [f"차이(챔퍼) 평균 {result['chamfer_mean']:.4f}",
                 f"같은 메쉬 재샘플 {result['chamfer_floor']:.4f}", f"상위 5% {result['chamfer_p95']:.4f}",
                 f"조각 CPU {result['cpu_raw']['components']} / GPU {result['gpu_raw']['components']}",
                 f"면 CPU {result['cpu_raw']['faces']:,} / GPU {result['gpu_raw']['faces']:,}",
                 '(물체 크기 1 기준 거리)']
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
