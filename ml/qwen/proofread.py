"""Offline diagnostic for the explicit, reversible browser proofreader.

Only PP-OCRv5 proposes changes. A separate PP-OCRv4 checkpoint observes the
same results without participating in selection. Neither measures authorship.
The browser uses a larger canvas, so this is a simulation on cached 48px tiles.
"""
import argparse
import csv
import hashlib
import json
import zipfile
import cv2
import numpy as np

from episodes import session
from fetch import WORK
from metrics import Evaluator, aggregate

FOLDER = WORK / "readability"
WHEEL = "rapidocr_onnxruntime-1.4.4-py3-none-any.whl"
ONNX = "ch_PP-OCRv4_rec_infer.onnx"
CHECKSUM = "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"


def reader_v4():
    path = FOLDER / ONNX
    if not path.exists():
        with zipfile.ZipFile(FOLDER / WHEEL) as archive:
            data = archive.read("rapidocr_onnxruntime/models/" + ONNX)
        if hashlib.sha256(data).hexdigest() != CHECKSUM:
            raise ValueError("Check the RapidOCR release")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected PP-OCRv4 model")
    model = session(path)
    words = [""] + model.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    if len(words) != model.get_outputs()[0].shape[2]:
        raise ValueError("Mismatched dictionary")
    return model, words


def read(model, words, tiles):
    out = []
    key = model.get_inputs()[0].name
    for i in range(0, len(tiles), 24):
        x = np.repeat(1 - 2 * tiles[i : i + 24, None], 3, axis=1).astype("f")
        for line in model.run(None, {key: x})[0].argmax(-1):
            out.append("".join(words[k] for j, k in enumerate(line)
                               if k and (not j or k != line[j - 1]) and words[k].strip()))
    return np.array(out)


def scales(tiles):
    small = np.zeros_like(tiles)
    small[:, 3:-3, 3:-3] = np.stack([
        cv2.resize(t, (42, 42), interpolation=cv2.INTER_AREA) for t in tiles
    ])
    return tiles, small


def choices(current, standard, base):
    """0 = keep, 1 = Transfer, 2 = base. Both scales must agree."""
    if any(x.shape != (len(current), 2) for x in (current, standard, base)):
        raise ValueError("Two readings required")
    missed = ~current.any(axis=1)
    return np.where(missed, np.where(standard.all(1), 1, np.where(base.all(1), 2, 0)), 0)


def compare(evaluator, images, methods, names, save=None):
    v4, words = reader_v4()
    labels = np.asarray(evaluator.labels)
    groups = np.asarray(names)
    unique = sorted(set(names))
    if len(labels) != len(names):
        raise ValueError("Metrics do not align")
    valid = np.isin(labels, words)
    v5, independent, outputs = {}, {}, {}
    result = dict(samples=len(names), v4_covered=int(valid.sum()), methods={})
    for name in ["base", "transfer", *methods]:
        x = np.asarray(images[name]).reshape(-1, 48, 48)
        outputs[name] = x
        v5[name] = np.column_stack([read(evaluator.ocr, evaluator.dictionary, s) == labels
                                    for s in scales(x)])
        independent[name] = read(v4, words, x) == labels
    for name in methods:
        policy = choices(v5[name], v5["transfer"], v5["base"])
        options = [name, "transfer", "base"]
        rr = np.arange(len(labels))
        new = np.stack([outputs[k] for k in options])[policy, rr]
        before = independent[name]
        after = np.stack([independent[k] for k in options])[policy, rr]
        original = v5[name][:, 0]
        selected = np.stack([v5[k][:, 0] for k in options])[policy, rr]
        metrics, _ = evaluator.evaluate(outputs[name])
        updated, _ = evaluator.evaluate(new)

        def summarize(idx):
            return dict(
                samples=int(idx.sum()),
                inspect=int((idx & ~v5[name].all(1)).sum()),
                transfer=int((idx & (policy == 1)).sum()),
                base=int((idx & (policy == 2)).sum()),
                v5=[int((idx & match).sum()) for match in (original, selected)],
                v4_covered=int((idx & valid).sum()),
                v4=[int((idx & valid & match).sum()) for match in (before, after)],
                v4_gains=int((idx & valid & ~before & after).sum()),
                v4_losses=int((idx & valid & before & ~after).sum()),
                pre=aggregate(metrics, idx),
                post=aggregate(updated, idx),
            )
        row = summarize(np.ones(len(labels), dtype=bool))
        print(name, "suggestions", row["transfer"], row["base"], "v5", row["v5"], "v4", row["v4"],
              "gains/losses", row["v4_gains"], row["v4_losses"],
              "MAE", [round(row[k]["density"], 6) for k in ("pre", "post")], flush=True)
        row["groups"] = {str(g): summarize(groups == g) for g in unique}
        result["methods"][name] = row
        if save:
            np.savez_compressed(save / (name + ".npz"), policy=policy, before=before, after=after,
                                valid=valid, read=v5[name], updated=new, labels=labels, groups=groups)
    return result


def evaluate(split):
    folder = WORK / "evaluation" / split
    with (folder / "transfer.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = [row["query"] for row in rows]
    names = [row["face"] for row in rows]
    dest = FOLDER / split
    dest.mkdir(exist_ok=True, parents=True)
    with np.load(folder / "outputs.npz") as tiles:
        evaluator = Evaluator(labels, tiles["target"])
        result = compare(evaluator, tiles, ["student", "teacher03"], names, dest)
    (dest / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["selected-dev", "heldout"])
    evaluate(parser.parse_args().split)
