"""Comparison sheet (1600 px wide, Korean labels) from the bake-off folder.

  uv run --with pillow python bakeoff/compare_sheet.py <out_dir> <name>:<korean label>...
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
FONT_BOLD = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
WIDTH, LEFT, LABEL, THUMB = 1600, 260, 300, 260
ROWS = [('idol_tsdf', 'A  Idol → TSDF 메쉬'), ('idol_poisson', "A' Idol → Poisson(참고)"), ('triposr', 'B  TripoSR'),
        ('trellis_vulkan', 'C  TRELLIS.2 q4 (Vulkan)'), ('trellis_hip', "C' TRELLIS.2 q4 (HIP)"),
        ('triposg', 'D  TripoSG (ROCm7)'), ('hunyuan_shape', 'E  Hunyuan3D-2.1 형태'),
        ('hunyuan', "E' Hunyuan3D-2.1 PBR 텍스처")]
BACKGROUND = (238, 238, 238)


def font(size, bold=False):
    path = FONT_BOLD if bold and os.path.exists(FONT_BOLD) else FONT
    return ImageFont.truetype(path, size)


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
    draw.text((20, 18), 'RX 570(gfx803) 로컬 이미지→3D 비교 (모두 로컬 GPU)', fill='black',
              font=font(30, True))
    top = header
    for item in objects:
        name, label = item.split(':', 1)
        folder = os.path.join(out_dir, name)
        draw.rectangle([0, top, WIDTH, top + 34], fill=(40, 40, 40))
        draw.text((14, top + 5), label, fill='white', font=font(22, True))
        for k, angle in enumerate(('정면(입력 방향)', '90°', '180°', '270°')):
            draw.text((LEFT + LABEL + k * THUMB + 8, top + 8), angle, fill=(220, 220, 220), font=font(17))
        top += 40
        crop = Image.open(os.path.join(folder, 'input.png')).convert('RGBA')
        crop.thumbnail((LEFT - 20, LEFT - 20))
        canvas = Image.new('RGBA', (LEFT - 20, LEFT - 20), BACKGROUND + (255,))
        canvas.alpha_composite(crop, ((canvas.width - crop.width) // 2, (canvas.height - crop.height) // 2))
        sheet.paste(canvas.convert('RGB'), (10, top + 10))
        draw.text((14, top + LEFT), '입력 크롭(배경 제거)', fill='black', font=font(17))
        for r, (mesh, row_label) in enumerate(rows[name]):
            y = top + r * THUMB
            m = metrics[name][mesh]
            draw.text((LEFT + 8, y + 14), row_label, fill='black', font=font(19, True))
            lines = [f"시간 {m['seconds_total']}초 (모델 {m['seconds_model']}초)",
                     f"삼각형 {m['triangles']:,}개",
                     f"닫힌 메쉬: {'예' if m['watertight'] else '아니오'}",
                     f"실루엣 IoU(최적 시점) {m['iou_best']:.2f}",
                     f"VRAM 최대 {m['peak_vram_gb']}GB"]
            for i, line in enumerate(lines):
                draw.text((LEFT + 8, y + 50 + i * 26), line, fill=(50, 50, 50), font=font(17))
            for k, angle in enumerate((0, 90, 180, 270)):
                path = os.path.join(folder, 'renders', f'{mesh}_{angle:03d}.png')
                sheet.paste(thumb(path, THUMB - 6), (LEFT + LABEL + k * THUMB, y + 3))
        top += max(THUMB * len(rows[name]), LEFT + 40)
    draw.text((20, sheet.height - 30), '같은 크롭·같은 조명·같은 카메라(고도 20°), Blender Cycles. IoU: 72개 시점 중 입력 마스크와 가장 맞는 실루엣(박스 정렬).',
              fill=(90, 90, 90), font=font(16))
    sheet.save(os.path.join(out_dir, 'compare.png'))
    print(sheet.size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
