"""Separate writer/style splits and character splits for the Qwen experiments."""

from concurrent.futures import ProcessPoolExecutor
import json
import cv2
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fetch import FONTS, ROOT, WORK

BASE = ("j2", "j8", "yo", "xiao")
OLD = BASE + ("j1", "j3", "j4", "j5", "wen", "marker")
TRAIN = OLD + ("mao", "zhi", "cool")
DEV = ("j6", "long", "j7")
TEST = ("nani", "ma", "j9")
DATA = WORK / "corpus"
K = 16


def build_splits():
    tables = {}
    previous = set()
    for name in TRAIN + DEV + TEST:
        with TTFont(FONTS / (name + ".ttf")) as font:
            table = {chr(k) for k in font.getBestCmap() if 0x4E00 <= k < 0xA000}
        tables[name] = table
        if name in OLD + ("j6",):
            # Reproduce the character sampler in ml/prepare.py, including seed.
            previous.update(
                np.random.default_rng(703).choice(sorted(table), min(len(table), 3400), replace=False)
            )
    old = (FONTS / "paired/chars.txt").read_text()
    old_benchmark = set((ROOT / "ml/characters.txt").read_text())
    dictionary = set(json.loads((ROOT / ".local/assets/ready/dict.json").read_text()))
    known = set.intersection(*(tables[n] for n in TRAIN + DEV)) & dictionary
    train = "".join(c for c in old[:-256] if c in known)
    dev = "".join(c for c in old[-256:] if c in known)
    common = (
        (set.intersection(*(tables[n] for n in BASE + TEST)) & dictionary) - set(old) - old_benchmark
    )
    rng = np.random.default_rng(4129)
    test = "".join(rng.permutation(sorted(common - previous))[:128])
    refs = "".join(rng.permutation(sorted(common - set(test)))[: 2 * K])
    assert len(train) >= 2000 and len(dev) >= 128 and len(test) == 128 and len(refs) == 2 * K
    full = train + dev + test + refs
    assert len(full) == len(set(full)) and not set(full) & old_benchmark
    assert not (set(test) & previous) and not (set(TEST) & set(TRAIN + DEV))
    return {"train": train, "dev": dev[:128], "test": refs + test}


def raster(face, ch, size=48):
    im = Image.new("L", (152, 152))
    ImageDraw.Draw(im).text((76, 76), ch, font=face, anchor="mm", fill=255)
    box = im.getbbox()
    if box is None:
        raise ValueError(f"Blank glyph {ch}")
    im = im.crop(box)
    scale = size * 0.75 / max(im.size)
    im = im.resize(tuple(max(1, round(d * scale)) for d in im.size), Image.Resampling.LANCZOS)
    out = Image.new("L", (size, size))
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return np.asarray(out)


def render(job):
    name, subsets = job
    face = ImageFont.truetype(str(FONTS / (name + ".ttf")), 108)
    for key, chars in subsets:
        path = DATA / f"{key}-{name}.npy"
        np.save(path, np.stack([raster(face, ch) for ch in chars]))
    return name


def data(split):
    chars = json.loads((DATA / "splits.json").read_text())[split]
    names = {"train": TRAIN, "dev": BASE + DEV, "test": BASE + TEST}[split]
    return chars, {name: np.load(DATA / f"{split}-{name}.npy").astype("f") / 255 for name in names}


def transform(y, p):
    """Apply one shared writer perturbation to all references and queries."""
    if not np.any(p):
        return y
    a, b, c, d, ink = p
    mat = np.array([[1 + a, b, -23.5 * (a + b)], [c, 1 + d, -23.5 * (c + d)]], dtype="f")
    z = np.stack([cv2.warpAffine(i, mat, (48, 48)) for i in y])
    grouped = z.reshape(-1, 48)
    filt = cv2.dilate if ink > 0 else cv2.erode
    return (
        grouped
        + abs(ink) * (filt(grouped, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) - grouped)
    ).reshape(z.shape)


def tasks(split, chars, count=40, paired=False):
    if split == "train":
        rng = np.random.default_rng(6547)
        other = np.random.default_rng(7929)
        second = []
        for i in range(count):
            # All writers see the same sets of reference characters, so the
            # language model cannot use a specific text string as a writer ID.
            idx = rng.choice(len(chars), K, replace=False)
            alt = other.choice(np.setdiff1d(np.arange(len(chars)), idx), K, replace=False)
            for name in TRAIN:
                p = np.zeros(5, dtype="f")
                if i % 3:
                    p = (rng.uniform(-1, 1, 5) * [0.105, 0.22, 0.125, 0.105, 0.27]).astype("f")
                yield name, idx, None, p
                if paired:
                    second.append((name, alt, None, p))
        yield from second
    elif split in ("dev", "test"):
        for name in DEV if split == "dev" else TEST:
            for i, idx in enumerate(np.arange(2 * K).reshape(2, K)):
                query = np.arange(2 * K, len(chars)).reshape(2, -1)[i]
                yield name, idx, query, np.zeros(5, dtype="f")
    else:
        raise ValueError(split)


def nearest(tiles, support, y):
    def pooled(x):
        return x.reshape(-1, 16, 3, 16, 3).mean((2, 4))

    return min(BASE, key=lambda n: np.abs(pooled(tiles[n][support]) - pooled(y)).mean())


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    splits = build_splits()
    (DATA / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=2) + chr(10))
    print({s: len(c) for s, c in splits.items()}, flush=True)
    jobs = []
    for name in TRAIN + DEV + TEST:
        subsets = [
            (s, c)
            for s, c in splits.items()
            if name in BASE or name in {"train": TRAIN, "dev": DEV, "test": TEST}[s]
        ]
        jobs.append((name, subsets))
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(render, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
