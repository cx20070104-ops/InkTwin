"""Build a portable HTML report with all open-font rounds, never private glyphs."""

import base64
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
from fetch import ROOT, WORK
from collect import read, RUNS

DATA = Path(__file__).parent / "results"


def jpg(file):
    buf = BytesIO()
    with Image.open(file) as im:
        im.convert("RGB").save(buf, format="JPEG", optimize=True, quality=86, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def report():
    r = read(DATA / "rounds.json")
    assert set(r["runs"]) == set(RUNS)
    for name in RUNS:
        for step in r["runs"][name]["history"]:
            path = WORK / "runs" / name / ("round-%02d" % step["round"])
            assert step == read(path / "metrics.json")
            step["image"] = jpg(path / "comparison.png")
    r["heldout"] = read(DATA / "heldout.json")
    r["writers"] = read(DATA / "writers.json")
    r["example"] = jpg(DATA / "heldout.jpg")
    doc = (Path(__file__).parent / "report.html").read_text()
    payload = json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\u003c"
    )
    file = ROOT / "outputs" / "InkTwin-训练与评测.html"
    file.parent.mkdir(exist_ok=True)
    file.write_text(doc.replace("__REPORT__", payload))
    print(file, file.stat().st_size)


if __name__ == "__main__":
    report()
