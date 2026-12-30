"""Make the A4 reference sheet and synthetic fixtures for browser verification."""

from pathlib import Path
import argparse
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
FACE = ROOT / ".local/fonts"
QA = ROOT / ".local/qa"
ROWS = [
    "春风吹过山间小路",
    "白云映在碧水中央",
    "午后阳光穿透树叶",
    "我用蓝笔记录今天",
    "窗外飞鸟掠向远方",
    "星月相伴静夜安宁",
]
W, H = A4
FORMULAS = {
    "A": ["01234567", "89abcdef", "ghijklmn", "opqrstuv", "wxyzEFGI", "MPRTUVWB"],
    "B": ["ACDHJKLN", "OQSXYZΔΩ", "αβγδεζηθ", "ικλμνξοπ", "ρστυφχψω", "+−=×∫∑∂∇"],
}
X = [W / 2 + (i - 3.5) * 60 for i in range(8)]
Y = [198 + i * 100 for i in range(6)]
MARKS = [(36, 120), (W - 36, 120), (W - 36, 764), (36, 764)]
INK, ACCENT, QUIET = "#132945", "#2252cb", "#445a72"


def make(path, filled=False, kind=""):
    c = canvas.Canvas(str(path), pagesize=A4, invariant=1, pageCompression=1)
    title = "公式符号采集纸 " + kind if kind else "个人字迹采集纸"
    c.setTitle("InkTwin • " + title)
    c.setAuthor("InkTwin")

    def color(s):
        c.setFillColor(HexColor(s))

    def text(x, y, s, size=11, fill=INK, font="wen", align="left"):
        color(fill)
        c.setFont(font, size)
        method = dict(left=c.drawString, mid=c.drawCentredString, right=c.drawRightString)[align]
        method(x, H - y, s)

    def rule(y):
        c.setStrokeColor(HexColor("#d6dfed"))
        c.setLineWidth(0.7)
        c.line(36, H - y, W - 36, H - y)

    text(36, 47, "InkTwin", 18, ACCENT, "Helvetica-Bold")
    text(W - 36, 45, "A4   /   48", 11, QUIET, "Helvetica-Bold", "right")
    text(36, 78, title, 22)
    caption = {"A": "数字、常用变量和字母。", "B": "大写字母、希腊字母和运算符。"}.get(
        kind, "每格写一个字，按平常的习惯书写。"
    )
    text(W - 36, 76, caption, 11, QUIET, align="right")
    rule(94)
    text(
        W / 2,
        124,
        "用深色笔书写，不常用的符号可以留空。拍全四角方标和左上短线。"
        if kind
        else "用深色笔写在空格内，笔画与边框留一点距离。拍照时保留四个黑色方标。",
        11,
        QUIET,
        align="mid",
    )
    if kind:
        color("#0b1017")
        for x in (58, 75 if kind == "A" else 92):
            c.rect(x - 4, H - 127, 8, 14, stroke=0, fill=1)
    for j, row in enumerate(FORMULAS[kind] if kind else ROWS):
        for i, ch in enumerate(row):
            x, y = X[i], Y[j]
            text(x, y - 36, ch, 15, INK, align="mid")
            c.setLineWidth(0.75)
            c.setStrokeColor(HexColor("#b7c9e0"))
            c.roundRect(x - 27, H - y - 27, 54, 54, 3, stroke=1, fill=0)
            if filled:
                text(
                    x,
                    y + 11,
                    ch,
                    34 if kind else 38,
                    "#152858",
                    "symbols" if kind == "B" else "sample",
                    "mid",
                )
    for i, (x, y) in enumerate(MARKS):
        color("#0b1017")
        c.rect(x - 9, H - y - 9, 18, 18, stroke=0, fill=1)
        if i == 0:
            color("#ffffff")
            c.rect(x - 4, H - y - 4, 8, 8, stroke=0, fill=1)
    text(
        W / 2,
        768,
        "在「学习我的字迹」中选择「导入采集纸」，核对切出的字形后再应用。",
        11,
        QUIET,
        align="mid",
    )
    rule(789)
    text(36, 812, "仅采集本人或已获授权的字迹。", 10, QUIET)
    text(W - 36, 812, "InkTwin    /    " + (kind or "01"), 10, QUIET, "Helvetica", "right")
    c.showPage()
    c.save()


def fixtures(kind=""):
    import cv2
    import numpy as np
    from PIL import Image
    import pypdfium2 as pdfium

    QA.mkdir(exist_ok=True, parents=True)
    prefix = "practice" + ("-" + kind if kind else "")
    path = QA / (prefix + "-filled.pdf")
    make(path, True, kind)
    pdf = pdfium.PdfDocument(path)
    page = pdf[0]
    image = page.render(scale=2.5).to_pil().convert("RGB")
    image.save(QA / (prefix + ".jpg"), quality=90)
    width, height = image.size
    mat = cv2.getPerspectiveTransform(
        np.float32([(0, 0), (width, 0), (width, height), (0, height)]),
        np.float32([(215, 90), (1580, 170), (1680, 1980), (58, 2170)]),
    )
    photo = cv2.warpPerspective(np.asarray(image), mat, (1800, 2260), borderValue=(101, 102, 112))
    shadow = np.linspace(0.72, 1.0, 1800)[None, :, None]
    pixels = photo.astype(float) * shadow + np.random.default_rng(144).normal(0, 1.3, photo.shape)
    photo = Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
    photo.rotate(90, expand=True).save(QA / (prefix + "-rotated.jpg"), quality=84)
    image.crop((180, 0, width, height)).save(QA / (prefix + "-cropped.png"))
    pdf.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", action="store_true")
    args = parser.parse_args()
    pdfmetrics.registerFont(TTFont("wen", str(FACE / "wen.ttf")))
    assert len(set("".join(ROWS))) == 48
    make(ROOT / "public/practice.pdf")
    for kind in FORMULAS:
        make(ROOT / ("public/symbols-" + kind + ".pdf"), kind=kind)
    if args.fixtures:
        pdfmetrics.registerFont(TTFont("sample", str(FACE / "j7.ttf")))
        pdfmetrics.registerFont(TTFont("symbols", str(FACE / "yo.ttf")))
        fixtures()
        for kind in FORMULAS:
            fixtures(kind)
