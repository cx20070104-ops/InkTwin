"""Fixed, open-font symbol curriculum. No user or research-only data are read."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

import numpy as np
from fetch import REV, ROOT

HERE = ROOT / ".local/joins/openfonts"
SPEC = Path(__file__).with_name("math-fonts.json")
FONT_LIST = json.loads(SPEC.read_text())
CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
PROMPT = "观察这些手写数字和字母的笔形、斜度与粗细。"


def fetch(row):
    from fontTools.ttLib import TTFont

    key = row["key"]
    for source, oid, suffix in [
        (row["file"], row["oid"], ".ttf"),
        ("ofl/" + key + "/OFL.txt", row["license"], "-OFL.txt"),
    ]:
        result = HERE / (key + suffix)
        tmp = HERE / (key + suffix + ".part")
        if not result.exists():
            url = (
                "https://raw.githubusercontent.com/google/fonts/"
                + FONT_LIST["revision"]
                + "/"
                + quote(source)
            )
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--retry-all-errors",
                    "--max-time",
                    "70",
                    "--connect-timeout",
                    "15",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
        content = (result if result.exists() else tmp).read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(content)).encode() + bytes([0]) + content).hexdigest()
        if actual != oid:
            raise ValueError("Incorrect Git object: " + source)
        if suffix.endswith(".txt") and b"OPEN FONT LICENSE" not in content.upper():
            raise ValueError(source)
        if not result.exists():
            tmp.replace(result)
    with TTFont(HERE / (key + ".ttf")) as font:
        missing = set(CHARS) - set(map(chr, font.getBestCmap()))
        if missing:
            raise ValueError((key, missing))
    return key


def download():
    HERE.mkdir(parents=True, exist_ok=True)
    errors = []

    def attempt(row):
        try:
            return fetch(row)
        except Exception as e:
            errors.append(row["key"])
            print(row["key"], e, flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for n, key in enumerate(pool.map(attempt, FONT_LIST["fonts"])):
            if (n + 1) % 10 == 0:
                print(n + 1, key, flush=True)
    if errors:
        raise RuntimeError("Failed checks: " + ", ".join(errors))


def rows(part):
    return [f for f in FONT_LIST["fonts"] if f["split"] == part]


def episodes(part):
    rng = np.random.default_rng({"train": 1451, "dev": 1452, "test": 1453}[part])
    for i in range(12 if part == "train" else 2):
        # Shared references across families prevent the prompt from revealing style.
        alphabet = rng.permutation(len(CHARS))
        for j, row in enumerate(rows(part)):
            p = np.zeros(5, "f")
            if part == "train" and i % 3:
                p = (rng.uniform(-1, 1, 5) * [0.075, 0.16, 0.073, 0.07, 0.23]).astype("f")
            yield j, alphabet[:16], alphabet[16:24], alphabet[24:], p


def pictures(part):
    from PIL import ImageFont
    from corpus import raster

    out = []
    for item in rows(part):
        font = ImageFont.truetype(str(HERE / (item["key"] + ".ttf")), 108)
        out.append(np.stack([raster(font, c) for c in CHARS]))
    return np.stack(out)


def prepare(part, encoder):
    import time
    from corpus import transform

    start = time.monotonic()
    dest = HERE / "cache" / part
    dest.mkdir(parents=True, exist_ok=True)
    tiles = pictures(part)
    jobs = list(episodes(part))
    target = []
    residual = []
    attention = []
    reference = []
    for i, (j, support, validation, query, params) in enumerate(jobs):
        if len(set(np.r_[support, validation, query])) != len(CHARS):
            raise ValueError("Overlapping samples")
        images = transform(tiles[j].astype("f") / 255.0, params)
        images = np.rint(images * 255).clip(0, 255).astype("uint8")
        target.append(images)
        x = images[support].astype("f") / 255.0
        key = hashlib.sha256((REV + PROMPT).encode() + x.tobytes()).hexdigest()
        path = dest / f"{i:04}.npz"
        if not path.exists():
            r, a, h = encoder(x)
            if not np.isfinite(h).all():
                raise ValueError("Invalid Qwen output")
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, key=key, r=r, a=a, h=h)
            path.with_suffix(".tmp").replace(path)
        with np.load(path) as f:
            if key != f["key"].item():
                raise ValueError("Changed Qwen input")
            residual.append(f["r"])
            attention.append(f["a"])
            reference.append(f["h"])
        if (i + 1) % 60 == 0 or i + 1 == len(jobs):
            print(part, i + 1, len(jobs), round(time.monotonic() - start, 2), flush=True)
    face, support, valid, query, _ = map(np.stack, zip(*jobs))
    np.savez(
        HERE / (part + ".npz"),
        face=face,
        support=support,
        valid=valid,
        query=query,
        images=np.stack(target),
        residual=residual,
        attention=attention,
        reference=reference,
        letters=CHARS,
        revision=REV,
        spec=hashlib.sha256(SPEC.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "encode", "final"])
    args = parser.parse_args()
    download()
    if args.action != "download":
        if args.action == "final" and not (HERE / "selection.json").exists():
            raise ValueError("Lock model selection first")
        from encode import Encoder

        enc = Encoder(PROMPT)
        for part in ["test"] if args.action == "final" else ["dev", "train"]:
            prepare(part, enc)
