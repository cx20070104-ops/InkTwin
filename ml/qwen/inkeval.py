"""Lock all decisions on dev, then report the untouched online-ink test once.

All per-writer and per-glyph evidence stays in private research storage.
Only the aggregated report and checkpoint digests can leave that directory.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from fetch import ROOT, WORK, REV
from fit import json_file, restore
from inkbank import Table, pooled
from inkdata import HERE, plan
from inkfit import audit, baseline
from inkmetrics import Recognition, relative
from inknet import InkModel, TensorData, content_prior, predict
from proofread import CHECKSUM

LOCK = HERE / "locked.json"
METRICS = ("density", "ink", "chamfer", "dtw", "pen_mae", "pen_exact", "ssim", "ocr")
DOMAINS = ("han", "math")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def selection():
    if read(HERE / "protocol.json") != plan():
        raise ValueError("Split changed")
    checkpoints = {}
    for kind in ("joint", "frozen", "image", "motion"):
        for suffix, seed in [("02", 6362), ("03", 8107)]:
            name = kind + suffix
            folder = HERE / "runs" / name
            args = read(folder / "args.json")
            best = read(folder / "best.json")
            history = read(folder / "rounds.json")
            keep = [row for row in history if row["accepted"]]
            if (args["kind"], args["seed"], args["guard"]) != (kind, seed, True):
                raise ValueError("Unexpected configuration: " + name)
            if (
                not keep
                or keep[-1]["round"] != best["selected"]
                or best["score"] != min(row["metrics"]["score"] for row in keep)
            ):
                raise ValueError("Invalid selected round: " + name)
            if sha(folder / best["path"]) != best["sha256"]:
                raise ValueError("Changed weights: " + name)
            checkpoints[name] = dict(
                **best, kind=kind, seed=seed, rounds=len(history), accepted=len(keep)
            )
    primary = min(checkpoints, key=lambda name: checkpoints[name]["score"])
    files = [
        "inkdata.py",
        "inkbank.py",
        "inknet.py",
        "inkfit.py",
        "inkmetrics.py",
        "inkeval.py",
        "network.py",
        "metrics.py",
    ]
    return dict(
        version=1,
        primary=primary,
        weights=checkpoints,
        qwen=REV,
        controls=["base", "guard_only", "shuffled", "no_lora"],
        protocol=sha(HERE / "protocol.json"),
        tail=sha(WORK / "frozen-tail.npz"),
        ocr4=CHECKSUM,
        ocr5=sha(ROOT / ".local/assets/inference.onnx"),
        bootstrap=dict(seed=21751, draws=5000, group="writer", fixed_queries=True),
        code={s: sha(Path(__file__).with_name(s)) for s in files},
    )


def lock():
    if LOCK.exists() or (HERE / "test.npz").exists():
        raise FileExistsError("Will not replace a decision after locking or seeing test data")
    data = selection()
    with LOCK.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
    print(data["primary"], sha(LOCK))


def swap_pairs(images, d):
    """Within each query compare direct and swapped pairings by centered ink.

    Pairs share writers and characters. These counts are descriptive, not
    independent trials. Exact ties are reported separately.
    """

    def unit(tiles):
        z = pooled(tiles).reshape(*d.valid.shape, -1).astype("float64")
        z -= z.mean(-1, keepdims=True)
        return z / np.maximum(1e-9, np.linalg.norm(z, axis=-1, keepdims=True))

    a, b = unit(images), unit(d.truth)
    out = {}
    for group, js in [("han", range(d.han)), ("math", range(d.han, len(d.labels)))]:
        deltas = []
        for j in js:
            ok = d.valid[:, j]
            sims = a[ok, j] @ b[ok, j].T
            direct = np.diag(sims)
            x = direct[:, None] + direct[None, :] - sims - sims.T
            deltas.extend(x[np.triu_indices(len(x), k=1)])
        x = np.asarray(deltas)
        win = int((x > 1e-8).sum())
        tie = int((np.abs(x) <= 1e-8).sum())
        out[group] = dict(wins=win, ties=tie, n=len(x), credit=(win + tie * 0.5) / max(len(x), 1))
    return out


def writer_totals(pred, d):
    w, j = np.where(d.valid)
    data = np.stack([pred[k] for k in METRICS], 1).astype("float64")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite predictions")
    out = np.zeros((len(d.writers), 2, len(METRICS) + 1))
    np.add.at(out, (w, (j >= d.han).astype("int32")), np.c_[data, np.ones(len(w))])
    return out


def resample(writers, settings):
    rng = np.random.default_rng(settings["seed"])
    n = len(writers)
    indices = rng.integers(n, size=(settings["draws"], n))
    counts = np.zeros(indices.shape, dtype="float64")
    np.add.at(counts, (np.arange(len(counts))[:, None], indices), 1)
    return np.vstack([np.ones(n), counts])


def boot(totals, counts, base=None):
    obs = np.einsum("iw,wgm->igm", counts, totals, optimize=True)
    if np.any(obs[:, :, -1] == 0):
        raise ValueError("Empty group in bootstrap")
    data = {}
    for j, group in enumerate(DOMAINS):
        row = {k: obs[:, j, i] / obs[:, j, -1] for i, k in enumerate(METRICS)}
        data.update({group + "_" + k: v for k, v in row.items()})
        reference = {
            k: np.maximum(1e-6, v if base is None else base[group + "_" + k]) for k, v in row.items()
        }
        data[group + "_relative"] = relative(row, reference)
    data["score"] = (data["han_relative"] + data["math_relative"]) * 0.5
    return data


def difference(a, b):
    result = {}
    for k in a:
        delta = a[k] - b[k]
        result[k] = dict(delta=float(delta[0]), ci95=np.quantile(delta[1:], [0.025, 0.975]).tolist())
    return result


def guarded_medoid(tensors, prior):
    initial = (-1.3 * tensors.features[..., -1] + prior).argmax(-1)
    which = initial.expand(tensors.count, -1).cpu().numpy().copy()
    return which, np.zeros((*which.shape, 6), "f")


@torch.no_grad()
def evaluate(part, device):
    config = selection()
    if part == "test" and (not LOCK.is_file() or read(LOCK) != config):
        raise ValueError("The selected models or evaluation changed after locking")
    dest = HERE / ("audit-" + part)
    dest.mkdir(exist_ok=part == "dev")
    json_file(dest / "manifest.json", config)
    primary = config["primary"]
    d = Table(part, True)
    tensors = TensorData(d, device)
    reader = Recognition()
    guard = content_prior(d, device)
    counts = resample(d.writers, config["bootstrap"])
    reports = {}
    stats = {}
    t0 = time.monotonic()

    def record(name, row):
        with np.load(dest / name / "predictions.npz") as pred:
            if name == "base" and not np.array_equal(
                pred["images"], np.broadcast_to(d.prototype[None, :, 0], d.truth.shape)
            ):
                raise ValueError("Rasterized anchor mismatch")
            row["swap_pairs"] = swap_pairs(pred["images"], d)
            stats[name] = boot(writer_totals(pred, d), counts, stats.get("base"))
            if abs(stats[name]["score"][0] - row.get("score", 1.0)) > 1e-5:
                raise ValueError("Bootstrap aggregation mismatch")
        reports[name] = row
        print(
            round(time.monotonic() - t0, 1),
            name,
            row.get("score", 1.0),
            row["han"]["correct"],
            row["math"]["correct"],
            flush=True,
        )

    base = baseline(dest, d, reader)
    record("base", base)
    record(
        "guard_only",
        audit(dest / "guard_only", d, *guarded_medoid(tensors, guard), reader, "可读性筛查对照", base),
    )
    for name, item in config["weights"].items():
        model = InkModel(item["kind"], device)
        epoch = restore(HERE / "runs" / name / item["path"], model)
        if epoch != item["selected"]:
            raise ValueError("Round mismatch")
        modes = {name: {}}
        if name == primary:
            modes.update(shuffled={"shuffle": True}, no_lora={"enabled": False})
        for key, kwargs in modes.items():
            which, params = predict(model, tensors, guard=guard, **kwargs)
            result = audit(dest / key, d, which, params, reader, "轨迹对照  ·  " + key, base)
            record(key, result)
            if part == "dev" and key == name and abs(result["score"] - item["score"]) > 1e-5:
                raise ValueError("Checkpoint replay differs: " + name)
        del model
    delta = {
        primary + "_minus_" + k: difference(stats[primary], s) for k, s in stats.items() if k != primary
    }
    for i in ("02", "03"):
        delta["joint" + i + "_minus_frozen" + i] = difference(stats["joint" + i], stats["frozen" + i])
    report = dict(
        split=part,
        writers=len(d.writers),
        primary=primary,
        conditions=reports,
        paired_deltas=delta,
        bootstrap=config["bootstrap"],
        protocol=config["protocol"],
    )
    if part == "test":
        report["locked"] = sha(LOCK)
    json_file(dest / "report.json", report)
    print("complete", part, primary, delta[primary + "_minus_base"]["score"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["dev", "lock", "test"])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if args.action == "lock":
        lock()
    else:
        evaluate(args.action, args.device)
