"""Spatial and trajectory metrics for the private online-ink experiment."""

import numpy as np
import cv2
from metrics import distances
from episodes import session
from fetch import ROOT
import json


def resample(path, n=40):
    """Arc-length sample without interpolating a line over a pen lift."""
    if not len(path):
        return np.zeros((n, 2), "f")
    delta = np.diff(path[:, :2], axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    lengths[path[:-1, 2] > 0.5] = 0
    lengths = np.cumsum(np.r_[0.0, lengths], dtype="f")
    if lengths[-1] == 0:
        return np.repeat(path[:1, :2], n, axis=0)
    # Repeated arc positions jump to the next stroke.
    s = np.linspace(0, lengths[-1], n, dtype="f")
    return np.stack([np.interp(s, lengths, path[:, d]) for d in range(2)], axis=1).astype("f")


def dtw(a, b):
    """Unconstrained dynamic time warping per sequence, cost / (n * 34px).
    This is a local convention. Pen-up counts are measured separately.
    """
    length = a.shape[1]
    assert a.shape == b.shape and a.shape[2] == 2
    out = []
    for start in range(0, len(a), 4096):
        x, y = a[start : start + 4096], b[start : start + 4096]
        # Only maintain adjacent DP rows. Shape time,time,batch for contiguous updates.
        x, y = x.transpose(1, 2, 0).copy(), y.transpose(1, 2, 0).copy()
        last = np.full((length + 1, x.shape[-1]), np.inf, dtype="f")
        last[0] = 0
        curr = last.copy()
        curr[0] = np.inf
        for i in range(length):
            d = np.sqrt((y[:, 0] - x[i, 0]) ** 2 + (y[:, 1] - x[i, 1]) ** 2)
            top = np.minimum(last[:-1], last[1:])
            for j in range(length):
                curr[j + 1] = d[j] + np.minimum(top[j], curr[j])
            curr, last = last, curr
            curr[0] = np.inf
        out.append(last[-1] / (length * 34.0))
    return np.concatenate(out)


def features(paths):
    """Descriptors computed only on references or on the gallery, never targets."""
    rows = []
    for p in paths:
        if not len(p):
            rows.append(np.zeros(15))
            continue
        u = p[:, :2]
        d = np.diff(u, axis=0)
        air = p[:-1, 2] > 0.5
        moves = d[~air]
        penup = d[air]
        length = np.linalg.norm(moves, axis=1)
        angle = np.arctan2(moves[:, 1], moves[:, 0])
        mean = lambda k: (
            (np.sin(k * angle) @ length, np.cos(k * angle) @ length) / np.maximum(1.0, length.sum())
        )
        rows.append(
            [
                p[:, 2].sum(),
                length.sum(),
                np.linalg.norm(penup, axis=1).sum(),
                *np.ptp(u, axis=0),
                *u.mean(0),
                *u.std(0),
                *mean(1),
                *mean(2),
                *mean(4),
            ]
        )
    return np.asarray(rows, "f")


def run_ocr(model, words, imgs):
    results = []
    for start in range(0, len(imgs), 32):
        z = (1.0 - 2.0 * imgs[start : start + 32, None]).astype("f").repeat(3, axis=1)
        ids = model.run(None, {model.get_inputs()[0].name: z})[0].argmax(-1)
        for seq in ids:
            results.append(
                "".join(
                    words[k]
                    for i, k in enumerate(seq)
                    if k and (i == 0 or k != seq[i - 1]) and words[k].strip()
                )
            )
    return np.array(results)


class Recognition:
    def __init__(self):
        base = ROOT / ".local/assets"
        self.model = session(base / "inference.onnx")
        self.words = json.loads((base / "ready/dict.json").read_text())
        self.cache = {}

    def read(self, imgs, labels):
        keys = [a.tobytes() for a in imgs]
        todo = {k: i for i, k in enumerate(keys) if k not in self.cache}
        if todo:
            pred = run_ocr(self.model, self.words, imgs[list(todo.values())])
            self.cache.update(zip(todo, pred))
        if len(self.cache) > 30000:
            self.cache = {k: self.cache[k] for k in keys}
        return np.array([self.cache[k] == c for k, c in zip(keys, labels)])


def assess(images, paths, predicted_count, d, valid, reader):
    reference = d.truth[valid].astype("f") / 255.0
    current = images[valid].astype("f") / 255.0
    metrics = distances(current, reference)
    metrics["dtw"] = dtw(paths[valid], d.trajectory[valid])
    metrics["pen_mae"] = np.abs(predicted_count[valid] - d.count[valid])
    metrics["pen_exact"] = predicted_count[valid] == d.count[valid]
    labels = np.broadcast_to(np.array(list(d.labels)), valid.shape)[valid]
    # PP-OCRv5 is a text reader, not our math grading network. Its agreement
    # on in-vocabulary symbols is descriptive, not a formula-accuracy metric.
    metrics["ocr"] = reader.read(current, labels)
    m = np.broadcast_to(np.arange(len(d.labels))[None, :] >= d.han, valid.shape)[valid]

    def block(mask):
        return dict(
            n=int(mask.sum()),
            correct=int(metrics["ocr"][mask].sum()),
            **{k: float(np.mean(v[mask])) for k, v in metrics.items()},
        )

    return dict(han=block(~m), math=block(m), total=block(np.ones_like(m))), metrics


def relative(row, baseline):
    return sum(
        weight * row[k] / np.maximum(1e-6, baseline[k])
        for k, weight in (
            ("density", 0.21),
            ("ink", 0.06),
            ("chamfer", 0.21),
            ("dtw", 0.26),
            ("pen_mae", 0.26),
        )
    )
