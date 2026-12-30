"""Optional noncommercial, writer-stratified stress test. Never package the data.

Uses the test file from Dept. EECS, Southern Taiwan University of Science and
Technology. Attribution and exact input revision are in README.md. Only
aggregate metrics leave this process. No trained weights are written to disk.
"""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageFont
import pyarrow.parquet as pq
from fontTools.ttLib import TTFont
import cv2
import torch
from torch import nn
from corpus import BASE, raster, nearest
from distill import Student
from episodes import fit_samples, session
from fetch import WORK, ROOT, FONTS
from fit import render, json_file
from metrics import Evaluator, aggregate
from network import Legacy, calibrated_pen
from personal import make_batch, compare

SHA = "fc5973519bee4cf290d95c9e4e50304a4c2405c0e079eb77aaf34abe2a04da93"
FOLDER = WORK / "independent"
SOURCE = FOLDER / "stusteecs_test.parquet"
SEED = 481032
EPISODES = 4
SUPPORT = 16
TRAIN = 16
VAL = 8
QUERIES = 64
SIZE = SUPPORT + TRAIN + VAL + QUERIES


def crop(raw):
    image = Image.open(BytesIO(raw)).convert("L")
    x = 255 - np.asarray(image)
    box = Image.fromarray((x > 38).astype("uint8")).getbbox()
    if box is None:
        return None
    ink = Image.fromarray(x).crop(box)
    shape = tuple(max(1, round(d * 36 / max(ink.size))) for d in ink.size)
    tile = ink.resize(shape, Image.Resampling.LANCZOS)
    out = Image.new("L", (48, 48))
    out.paste(tile, ((48 - tile.width) // 2, (48 - tile.height) // 2))
    return np.asarray(out, dtype="f") / 255


def source():
    with SOURCE.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected data file")
    allowed = set(json.loads((ROOT / ".local/assets/ready/dict.json").read_text()))
    for name in BASE:
        with TTFont(FONTS / (name + ".ttf")) as f:
            allowed &= {chr(c) for c in f.getBestCmap() if 0x4E00 <= c < 0xA000}
    data = pq.ParquetFile(SOURCE).read()
    groups = {}
    for i, (writer, ch) in enumerate(zip(data["writer_id"].to_pylist(), data["character"].to_pylist())):
        if ch in allowed:
            groups.setdefault(writer, {}).setdefault(ch, i)
    fonts = {k: ImageFont.truetype(str(FONTS / (k + ".ttf")), 108) for k in BASE}
    print("eligible", {int(k): len(v) for k, v in groups.items()}, flush=True)
    for w, group in sorted(groups.items()):
        letters, images = [], []
        for ch in np.random.default_rng(SEED + w).permutation(sorted(group)):
            im = crop(data["image"][group[ch]].as_py())
            if im is None:
                continue
            letters.append(ch)
            images.append(im)
            if len(images) == EPISODES * SIZE:
                break
        if len(set(letters)) != EPISODES * SIZE:
            raise ValueError("Insufficient distinct characters")
        for i in range(EPISODES):
            sl = slice(i * SIZE, (i + 1) * SIZE)
            chars, y = "".join(letters[sl]), np.stack(images[sl])
            tiles = {
                name: np.stack([raster(face, ch) for ch in chars[:SUPPORT]]).astype("f") / 255
                for name, face in fonts.items()
            }
            base = nearest(tiles, np.arange(SUPPORT), y[:SUPPORT])
            x = np.concatenate(
                (
                    tiles[base],
                    np.stack([raster(fonts[base], ch) for ch in chars[SUPPORT:]]).astype("f") / 255,
                )
            )
            yield int(w), i, chars, base, x, y


def personal(model, y, pairs, base, code, weight):
    # Only training and selection data enter the private adapter. The last
    # 64 characters are never passed to this function.
    assert y.shape == (SUPPORT, 48, 48) and len(pairs) == TRAIN + VAL
    fields = np.concatenate(([weight], code)).astype("<f4").tobytes()
    raw = bytes([1, BASE.index(base), TRAIN, VAL]) + fields + np.rint(255 * y).astype("uint8").tobytes()
    raw += np.rint(255 * pairs).astype("uint8").tobytes()
    return model.tune(raw)


def shape_vectors(images):
    """Normalize centered ink coverage. Uniform darkness changes cancel out."""
    cells = images.reshape(-1, 12, 4, 12, 4).mean((2, 4)).reshape(-1, 144)
    cells -= cells.mean(1, keepdims=True)
    return cells / np.maximum(np.linalg.norm(cells, axis=1, keepdims=True), 1e-8)


def matching(images, labels, names):
    """Paired same-character comparison, no writer recognition training.

    Each comparison includes two outputs and two genuine targets. Measure
    whether correct assignment beats swapping them. Common characters only.
    """
    chars = "".join(labels)
    groups = {}
    for i, (ch, group) in enumerate(zip(chars, names)):
        assert group not in groups.setdefault(ch, {})
        groups[ch][group] = i
    pairs = [(a, b) for same in groups.values() for a in same.values() for b in same.values() if a < b]
    left, right = np.array(pairs).T
    result = dict(
        pairs=len(pairs), distinct_chars=sum(len(same) > 1 for same in groups.values()), methods={}
    )
    truth = shape_vectors(np.concatenate(images["target"]))
    for name, predictions in images.items():
        vectors = shape_vectors(np.concatenate(predictions))
        # Difference between the mean correct and swapped cosine similarities.
        delta = ((vectors[left] - vectors[right]) * (truth[left] - truth[right])).sum(1) * 0.5
        wins, ties = int((delta > 1e-6).sum()), int((np.abs(delta) <= 1e-6).sum())
        result["methods"][name] = dict(
            shape_cosine=float((vectors * truth).sum(1).mean()),
            mean_margin=float(delta.mean()),
            wins=wins,
            ties=ties,
            paired_rate=(wins + ties / 2) / len(pairs),
        )
    return result


def run(output, controls=False):
    if output.exists():
        raise ValueError("Choose an unused results path")
    from native import Native

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    flow = session(ROOT / "public/flow.onnx")
    standard = Legacy()
    student = Student(local=True).eval().requires_grad_(False)
    params = torch.from_numpy(np.fromfile(ROOT / "public/refine-v1.bin", dtype="<f4"))
    assert len(params) == sum(p.numel() for p in student.parameters())
    nn.utils.vector_to_parameters(params, student.parameters())
    native = Native(prepare_tuning=True)
    methods = ["base", "transfer", "student", "teacher", "personal", "target"]
    if controls:
        methods += ["pen_only", "transfer40", "student40"]
    images = {k: [] for k in methods}
    names, labels, records = [], [], []
    overlap = set((FONTS / "paired/chars.txt").read_text()[:-256])
    for w, i, chars, base, x, y in source():
        fitted = fit_samples(flow, standard, x[:SUPPORT][None], y[:SUPPORT][None])
        code, weight = fitted["code"][0], float(fitted["weight"][0])
        pairs = np.stack((x[SUPPORT:-QUERIES], y[SUPPORT:-QUERIES]), axis=1)
        result = personal(native, y[:SUPPORT], pairs, base, code, weight)
        records.append(
            dict(
                group=w,
                episode=i,
                rounds=len(result["history"]),
                selected=result["selected"],
                validation=result["history"],
                transfer_char_overlap=sum(ch in overlap for ch in chars[-QUERIES:]),
            )
        )
        query = np.stack((x[-QUERIES:], y[-QUERIES:]), axis=1)
        b = make_batch(query, BASE.index(base), code, weight)
        b.update(
            pair=torch.from_numpy(fitted["pair"]), confidence=torch.from_numpy(fitted["confidence"])
        )
        with torch.no_grad():
            generated = dict(
                base=b["query"][0],
                transfer=render(b),
                student=render(b, *student(b)[:2]),
                target=b["truth"],
            )
            for name, key in (("teacher", "initial"), ("personal", "vector")):
                z = torch.tensor(result[key])[None]
                generated[name] = render(b, *compare(student, z, b))
            if controls:
                # Keep base choice fixed to isolate the benefit of extra samples.
                prior = b["prior"].reshape(-1, 2, 6, 6)
                generated["pen_only"] = render(b, prior, calibrated_pen(b["query"], prior, b["weight"]))
                extra = fit_samples(flow, standard, x[:-QUERIES][None], y[:-QUERIES][None])
                extended = make_batch(
                    query, BASE.index(base), extra["code"][0], float(extra["weight"][0])
                )
                extended.update(
                    pair=torch.from_numpy(extra["pair"]),
                    confidence=torch.from_numpy(extra["confidence"]),
                )
                generated["transfer40"] = render(extended)
                generated["student40"] = render(extended, *student(extended)[:2])
            for key in methods:
                images[key].append(generated[key].numpy())
        names.extend([w] * QUERIES)
        labels.append(chars[-QUERIES:])
        print("writer group", w, "episode", i, "selected", result["selected"], flush=True)
    evaluator = Evaluator(labels, np.concatenate(images["target"]))
    summary = dict(
        source_sha256=SHA,
        seed=SEED,
        episodes=EPISODES,
        samples=len(names),
        refs=SUPPORT,
        fit=TRAIN,
        validation=VAL,
        queries=QUERIES,
        records=records,
        methods={},
    )
    if controls:
        summary["matching"] = matching(images, labels, names)
        summary["blank_density"] = float(np.concatenate(images["target"]).mean())
        print("control", summary["matching"], summary["blank_density"], flush=True)
    metrics = {}
    for method in methods:
        values, _ = evaluator.evaluate(np.concatenate(images[method]))
        metrics[method] = values
        summary["methods"][method] = dict(
            total=aggregate(values),
            groups={str(w): aggregate(values, np.array(names) == w) for w in sorted(set(names))},
        )
        print(method, summary["methods"][method]["total"], flush=True)
    summary["comparisons"] = {}
    comparisons = [
        ("student", "transfer"),
        ("teacher", "transfer"),
        ("personal", "teacher"),
        ("personal", "transfer"),
    ]
    if controls:
        comparisons += [("personal", "student40"), ("personal", "transfer40"), ("personal", "pen_only")]
    for method, control in comparisons:
        delta = metrics[method]["density"] - metrics[control]["density"]
        groups = [float(delta[np.array(names) == w].mean()) for w in sorted(set(names))]
        summary["comparisons"][method + "_vs_" + control] = dict(
            mean_delta=float(delta.mean()),
            wins=int((delta < 0).sum()),
            ties=int((delta == 0).sum()),
            group_delta=groups,
            improved_groups=sum(d < 0 for d in groups),
        )
    json_file(output, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--output", default=FOLDER / "aggregate.json", type=Path)
    args = parser.parse_args()
    run(args.output, args.controls)
