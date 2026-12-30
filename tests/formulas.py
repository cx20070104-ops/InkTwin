"""Generate synthetic OCR and Office Math inputs in .local/qa/formulas."""
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from matplotlib.mathtext import math_to_image
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

BASE = Path(__file__).resolve().parents[1] / ".local" / "qa" / "formulas"
BASE.mkdir(parents=True, exist_ok=True)
samples = [
    r"E=mc^2", r"F=ma", r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}",
    r"\int_0^1 x^2\,dx=\frac{1}{3}", r"T=2\pi\sqrt{\frac{l}{g}}",
    r"\vec{F}=q(\vec{E}+\vec{v}\times\vec{B})", r"\sum_{k=1}^{n} k=\frac{n(n+1)}{2}",
    r"\nabla \times \vec{E}=-\frac{\partial\vec{B}}{\partial t}",
    r"v(t)=v_0+at", r"\lim_{x\to0}\frac{\sin x}{x}=1", r"\Delta U=Q-W",
    r"P=\frac{V^2}{R}",
]
(BASE / "labels.json").write_text(json.dumps(samples, indent=2), encoding="utf8")
for i, source in enumerate(samples):
    buf = io.BytesIO()
    math_to_image("$" + source + "$", buf, dpi=360, format="png")
    im = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")
    out = Image.new("RGB", im.size, "white")
    out.paste(im, mask=im.getchannel("A"))
    out.save(BASE / f"formula-{i:02}.png")
Image.new("RGB", (480, 120), "white").save(BASE / "empty.png")

w, h = A4
pdf = canvas.Canvas(str(BASE / "two-pages.pdf"), pagesize=A4, invariant=1)
pdf.setTitle("InkTwin / Equations")
for i, (topic, example, second) in enumerate([
    ("The simple pendulum", 4, 8),
    ("Quadratic equations", 2, 6),
], start=1):
    pdf.setFillColorRGB(.12, .22, .44)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(52, h-72, f"INKTWIN   /   EXERCISE   {i:02}")
    pdf.line(52, h-87, w-52, h-87)
    pdf.setFont("Helvetica-Bold", 25)
    pdf.drawString(52, h-143, topic)
    pdf.setFont("Helvetica", 14)
    pdf.drawString(52, h-186, "Read and copy the expression below.")
    pdf.drawString(52, h-462, "Then copy this expression for review.")
    for frac, num in [(.365, example), (.705, second)]:
        pic = Image.open(BASE / f"formula-{num:02}.png")
        scale = min(308 / pic.width, 99 / pic.height)
        fw, fh = pic.width * scale, pic.height * scale
        pdf.drawImage(ImageReader(pic), (w-fw)/2, (1-frac)*h-fh/2, fw, fh)
    pdf.setFont("Helvetica", 11)
    pdf.drawString(52, 55, f"Handwriting practice     /     Page {i} of 2")
    pdf.showPage()
pdf.save()

def m(tag, *children):
    return f"<m:{tag}>" + "".join(children) + f"</m:{tag}>"

def t(value):
    return m("r", m("t", escape(value)))

def exp(symbol, power="2"):
    return m("sSup", m("e", t(symbol)), m("sup", t(power)))

def fraction(a, b):
    return m("f", m("num", a), m("den", b))

def radical(x):
    return m("rad", '<m:radPr><m:degHide m:val="1"/></m:radPr>', m("deg"), m("e", x))

def equation(paragraph, *args, display=True):
    body = m("oMath", *args)
    if display:
        body = m("oMathPara", body)
    paragraph._p.append(parse_xml(body.replace(">", " "+nsdecls("m")+">", 1)))

def vector(symbol):
    return m("acc", '<m:accPr><m:chr m:val="⃗"/></m:accPr>', m("e", t(symbol)))

def newdoc():
    document = Document()
    document.core_properties.author = "InkTwin"
    document.core_properties.last_modified_by = "InkTwin"
    return document

doc = newdoc()
doc.add_paragraph("数学与物理公式练习")
p = doc.add_paragraph("质量与静能的关系为 ")
equation(p, t("E=m"), exp("c"), display=False)
p.add_run("。")
doc.add_paragraph("一、单摆的小角度振动")
equation(doc.add_paragraph(), t("T=2π"), radical(fraction(t("l"), t("g"))))
doc.add_paragraph("二、一元二次方程的求根公式")
equation(doc.add_paragraph(), m("sSub", m("e", t("x")), m("sub", t("1,2"))), t("="),
         fraction(t("−b±")+radical(exp("b")+t("−4ac")), t("2a")))
doc.add_paragraph("三、等差数列求和")
equation(doc.add_paragraph(), m("nary", '<m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>',
         m("sub", t("k=1")), m("sup", t("n")), m("e", t("k"))), t("="), fraction(t("n(n+1)"), t("2")))
doc.add_paragraph("四、洛伦兹力")
equation(doc.add_paragraph(), vector("F"), t("=q("), vector("E"), t("+"), vector("v"), t("×"), vector("B"), t(")"))
doc.add_paragraph("五、二维旋转矩阵")
matrix = m("m", *(m("mr", *(m("e", t(v)) for v in row)) for row in (("0", "−1"), ("1", "0"))))
equation(doc.add_paragraph(), t("R="), m("d", m("e", matrix)))
doc.add_paragraph("六、一个常用极限")
equation(doc.add_paragraph(), m("limLow", m("e", t("lim")), m("lim", t("x→0"))),
         fraction(m("func", m("fName", t("sin")), m("e", t("x"))), t("x")), t("=1"))
doc.save(BASE / "equations.docx")
doc = newdoc()
equation(doc.add_paragraph(), t("broken="), m("f", m("num", t("a")), m("den")))
equation(doc.add_paragraph(), m("borderBox", m("e", t("x+5"))))
p = doc.add_paragraph("保留这段内容。")
equation(p, t("F=ma"), display=False)
doc.save(BASE / "unsupported.docx")
