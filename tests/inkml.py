"""Render just the public MathWriting excerpt locally, without extracting paths.

The data are for a non-commercial diagnostic only. Never publish these files,
use them as personal profiles or fit model parameters to the test set.
"""
import hashlib
import json
import statistics
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageDraw

URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz"
SHA = "cba038def001480a89962b25cb20a60df4c4145e94c86ef9d2af65f192cb82bc"
folder = Path(__file__).resolve().parents[1]/".local"/"maths"/"external"
folder.mkdir(exist_ok=True, parents=True)
archive = folder/"sample.tgz"
if not archive.exists():
    with urlopen(URL, timeout=40) as source:
        archive.write_bytes(source.read())
assert hashlib.sha256(archive.read_bytes()).hexdigest() == SHA


def render(strokes, path):
    points = sum(strokes, [])
    left, top, right, bottom = bbox(points)
    scale = 1400 / max(1, right-left, bottom-top)
    size = [max(12, round((b-a)*scale)+44) for a,b in [(left,right),(top,bottom)]]
    spans = [max(x1-x0, y1-y0) for x0,y0,x1,y1 in map(bbox, strokes)]
    width = min(30, max(3, round(.048 * scale * statistics.median(spans))))
    picture = Image.new("L", size, 255)
    draw = ImageDraw.Draw(picture)
    for stroke in strokes:
        pts = [((x-left)*scale+22, (y-top)*scale+22) for x,y in stroke]
        draw.line(pts, fill=0, width=width, joint="curve")
        for x,y in [pts[0], pts[-1]]:
            r = width/2
            draw.ellipse((x-r,y-r,x+r,y+r), fill=0)
    picture.save(path)


def bbox(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


items = []
with tarfile.open(archive) as pack:
    for member in pack:
        if not member.isfile() or "/test/" not in member.name:
            continue
        ink = ET.fromstring(pack.extractfile(member).read())
        fields = {v.get("type"):v.text for v in ink.findall("{*}annotation")}
        assert fields["splitTagOriginal"] == "test" and fields["inkCreationMethod"] == "human"
        strokes = [[tuple(map(float, p.split()[:2])) for p in t.text.strip().split(",")]
                   for t in ink.findall("{*}trace")]
        name = f"test-{len(items):03}.png"
        render(strokes, folder/name)
        items.append({"file":name,"source":fields["normalizedLabel"]})
assert len(items)==100
(folder/"items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf8")
