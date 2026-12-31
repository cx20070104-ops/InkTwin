"""Prepare per-character candidate trajectories and target distances in private storage."""

import argparse
import hashlib
import numpy as np
from inkdata import HERE, plan, labels, HAN, MATH, REV
from inkmetrics import features, resample, dtw

K = 8


def load(part):
    with np.load(HERE / (part + ".npz")) as f:
        return {key: f[key] for key in f.files}


def trace(table, i, j):
    start, end = table["offsets"][i, j : j + 2]
    return table["points"][start:end]


def describe(d, idx):
    stats = []
    for w in range(len(d["writers"])):
        stats.append(features([trace(d, w, c) for c in idx]))
    return np.stack(stats)


def standardize(x, valid):
    v = valid[..., None]
    mu = (x * v).sum(0) / np.maximum(v.sum(0), 1)
    sd = np.sqrt((((x - mu) ** 2) * v).sum(0) / np.maximum(v.sum(0), 1))
    return mu.astype("f"), sd.astype("f").clip(0.015)


def pooled(a):
    return a.reshape(*a.shape[:-2], 12, 4, 12, 4).mean(axis=(-3, -1), dtype="f") / 255


def bank(d, chars):
    text = d["chars"].item()
    idx = [text.index(c) for c in chars]
    ref = describe(d, idx)
    counts = d["counts"][:, idx].astype("f")
    healthy = counts > 0
    mean, sd = standardize(ref, healthy)
    norm = ((ref - mean) / sd).clip(-3, 3)
    gallery = pooled(d["images"][:, idx]).reshape(len(counts), len(chars), 144)
    chosen = []
    quality = []
    for j, c in enumerate(chars):
        # Choose a medoid, followed by representatives at different lift
        # counts and slants. Targets never participate in choosing candidates.
        good = np.flatnonzero(healthy[:, j])
        if len(good) < K:
            raise ValueError("Insufficient gallery for " + c)
        x = gallery[good, j]
        z = norm[good, j]
        density = np.abs(x[:, None] - x[None]).mean(-1)
        stroke = np.abs(z[:, None, 0] - z[None, :, 0])
        diff = np.abs(z[:, None] - z[None]).mean(-1)
        cost = (6 * density + 0.13 * stroke + 0.14 * diff).mean(1)
        best = int(cost.argmin())
        scores = (cost - cost[best]) / max(cost.std(), 0.02)
        picks = [best]
        for k in range(1, K):
            diversity = (stroke[:, picks] * 0.5 + diff[:, picks] * 0.7 + density[:, picks] * 2).min(1)
            rank = diversity - 0.68 * scores
            rank[picks] = -np.inf
            picks.append(int(rank.argmax()))
        chosen.append(good[picks])
        quality.append(scores[picks])
    chosen = np.stack(chosen)
    q = np.stack(quality)
    ci = np.arange(len(chars))[:, None]
    count = counts[chosen, ci]
    style = norm[chosen, ci]
    meta = np.stack(
        [
            np.log1p(mean[:, 0]) / 2,
            sd[:, 0] / 2,
            mean[:, 3] / 34,
            mean[:, 4] / 34,
            np.log1p(mean[:, 1]) / 5,
            np.array([int(ord(c) >= 0x4E00) for c in chars], "f"),
        ],
        1,
    )
    descriptors = np.concatenate(
        [style, np.broadcast_to(meta[:, None, :], (*style.shape[:2], meta.shape[1])), q[..., None]],
        axis=-1,
    )
    col = np.broadcast_to(np.array(idx)[:, None], chosen.shape)
    images = d["images"][chosen, col]
    trajectory = np.stack(
        [[resample(trace(d, i, k)) for i, k in zip(row, j)] for row, j in zip(chosen, col)]
    )
    return dict(
        candidate=chosen,
        ci=col,
        prototype=images,
        guide=trajectory,
        features=descriptors,
        pcount=count,
        prior=q,
    )


def writer_signals(gallery, target):
    # Domain-specific normalized relative style. The 32 reference characters
    # are fixed, so no feature is computed against any query glyph.
    idx = np.arange(32)
    avg, sd = standardize(describe(gallery, idx), gallery["counts"][:, :32] > 0)
    ref = describe(target, idx)
    used = (target["counts"][:, :32] > 0).reshape(-1, 2, 16, 1)
    standardized = np.clip((ref - avg) / sd, -3, 3).reshape(-1, 2, 16, 15)
    return ((standardized * used).sum(2) / used.sum(2).clip(1)).astype("f")


def build(part):
    gallery = load("gallery")
    target = load(part)
    chars = labels(part)
    assert target["chars"].item() == HAN + MATH + chars
    assert not set(gallery["writers"]) & set(target["writers"])
    assert target["writers"].tolist() == plan()[part]["writers"]
    data = bank(gallery, chars)
    cond = writer_signals(gallery, target)
    count = target["counts"][:, 32:].astype("f")
    valid = count > 0
    if not np.all(valid.sum(0) > 0):
        raise ValueError("No examples for a query")
    truth = target["images"][:, 32:]
    traj = np.stack(
        [[resample(trace(target, i, j + 32)) for j in range(len(chars))] for i in range(len(count))]
    )
    a, b = pooled(data["prototype"]), pooled(truth)
    shape = np.stack([np.abs(b - a[:, i]).mean((-1, -2)) for i in range(K)], axis=2)
    time = np.stack(
        [
            dtw(
                traj.reshape(-1, 40, 2),
                np.broadcast_to(data["guide"][:, i], traj.shape).reshape(-1, 40, 2),
            ).reshape(count.shape)
            for i in range(K)
        ],
        axis=2,
    )
    pen = np.abs(count[..., None] - data["pcount"])
    loss = shape * 6 + time * 1.8 + pen * 0.25 / (1 + data["pcount"].mean(axis=1)[None, :, None] * 0.45)
    data.update(
        writers=target["writers"],
        signals=cond,
        truth=truth,
        trajectory=traj,
        count=count,
        valid=valid,
        rankcost=loss.astype("f"),
        labels=chars,
        han=len(plan()[part]["han"]),
    )
    dest = HERE / ("bank-" + part + ".npz")
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data)
    dest.with_suffix(".tmp").replace(dest)
    print(part, truth.shape, valid.sum(), "active queries", flush=True)


class Table:
    def __init__(self, part, need_qwen=True):
        self.part = part
        with np.load(HERE / ("bank-" + part + ".npz")) as f:
            for k in f.files:
                setattr(self, k, f[k])
        self.labels = self.labels.item()
        self.han = int(self.han)
        assert self.labels == labels(part)
        self.gallery = load("gallery")
        if need_qwen:
            cached = []
            raw = load(part)
            for i, writer in enumerate(self.writers):
                support = raw["images"][i, :32].astype("f") / 255
                key = hashlib.sha256(REV.encode() + support.tobytes()).hexdigest()
                with np.load(HERE / "features" / f"{writer}.npz") as f:
                    if key != f["key"].item():
                        raise ValueError("Incorrect Qwen references")
                    cached.append([f[k] for k in ("residual", "attention", "reference")])
            self.residual, self.attention, self.reference = map(np.stack, zip(*cached))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    for part in ["test"] if args.final else ["dev", "train"]:
        build(part)
