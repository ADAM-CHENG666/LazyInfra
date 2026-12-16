"""Redraw the introductory SVG, retaining its embedded kitten photograph.

Run from the repository root: python illustrations/scripts/draw_multimodal_inputs.py
"""
import base64
from html import escape
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image


def draw():
    asset = Path(__file__).resolve().parents[1] / "assets" / "image-text-modalities.svg"
    root = ElementTree.parse(asset).getroot()
    photo = next(node for node in root.iter() if node.tag.endswith("image")).get("href")
    with Image.open(BytesIO(base64.b64decode(photo.split(",", 1)[1]))) as image:
        # Sample a 4×4 area at the right cheek, keeping the connector outside the face.
        # RGB values precede preprocessing; the circle marks the sample center.
        pixels = [[image.getpixel((774 + x, 396 + y))[:3] for x in range(4)] for y in range(4)]
        image_width, image_height = image.size
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="700" height="690" viewBox="0 0 700 690" role="img" aria-labelledby="title desc">',
        '<title id="title">图像与文本的数字表示</title>',
        '<desc id="desc">上半部分保留小猫照片，放大一处四乘四像素并列出一个像素的红绿蓝数值；下半部分将同一个问题分为四个教学 token，与回答和 EOS 共六个位置，并展示示意 ID。</desc>',
        '<rect width="700" height="690" fill="#FFFFFF"/>',
        '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7" fill="#64748B"/></marker></defs>',
        '<g font-family="PingFang SC, Microsoft YaHei, sans-serif" fill="#17324D">',
    ]

    def text(x, y, value, size=22, color="#17324D", weight="400", anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def box(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#FFFFFF" stroke="{color}" stroke-width="1.5"/>')

    box(10, 10, 680, 260, "#9DCAC5")
    box(10, 290, 680, 380, "#A9BEDF")
    text(350, 48, "图像 → RGB 像素值", 27, "#107F7A", "600")
    parts.append(f'<image x="36" y="65" width="180" height="180" href="{photo}"/>')
    cx, cy = 36 + 776 / image_width * 180, 65 + 398 / image_height * 180
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="5" fill="none" stroke="#B96420" stroke-width="2"/>')
    parts.append(f'<line x1="{cx + 7:.2f}" y1="{cy:.2f}" x2="297" y2="{cy:.2f}" fill="none" stroke="#64748B" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#arrow)"/>')
    text(370, 75, "局部 4×4 像素", 22)
    for y, row in enumerate(pixels):
        for x, rgb in enumerate(row):
            color = "#" + "".join(f"{c:02x}" for c in rgb)
            parts.append(f'<rect x="{310 + x * 30}" y="{88 + y * 30}" width="30" height="30" fill="{color}" stroke="#FFFFFF"/>')
    parts.append('<rect x="310" y="88" width="30" height="30" fill="none" stroke="#B96420" stroke-width="2"/>')
    red, green, blue = pixels[0][0]
    text(552, 112, "左上像素的 RGB", 23)
    text(552, 151, f"({red}, {green}, {blue})", 25, "#107F7A", "600")
    text(552, 190, "每个数取 0—255", 22, "#52677A")
    text(432, 246, "三个数分别记录红、绿、蓝的强度", 24)

    text(350, 328, "文本 → token ID", 27, "#2865B0", "600")
    text(350, 365, "问题：图中是什么动物？", 24)
    question = [("图中", 11), ("是", 12), ("什么动物", 13), ("？", 14)]
    for index, (token, token_id) in enumerate(question):
        x = 45 + index * 155
        box(x, 385, 140, 50, "#A9BEDF")
        text(x + 70, 419, token, 25)
        text(x + 70, 469, f"ID {token_id}", 23, "#2865B0")
    text(350, 508, "回答与结束标记", 23)
    for x, token, token_id in [(200, "小猫", 21), (375, "EOS", 0)]:
        box(x, 522, 125, 50, "#A9BEDF")
        text(x + 62.5, 556, token, 25)
        text(x + 62.5, 607, f"ID {token_id}", 23, "#2865B0")
    text(350, 650, "4 个问题位置 + 1 个回答 + 1 个 EOS", 22, "#52677A")
    parts.extend(["</g>", "</svg>"])
    asset.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    draw()
