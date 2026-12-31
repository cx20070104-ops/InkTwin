"""CASIA-OLHWDB 2.0 research only. No images or fitted parameters leave local storage."""

import argparse, struct, json, hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from fetch import ROOT

HERE = ROOT / ".local/joins/research"
ARCHIVE = HERE / "WPTT2.0-Train.zip"
HASH = "e6060f1f4a67e8330a3e07dbc5b8861e6ea0af2dfdfe0e98c1d7aca9a53d4bd4"
TARGET = HERE / "lines"
MEASURES = ["pitch_height", "slope", "strokes_per_character", "wide_stroke_fraction"]
LOCK = TARGET / "selection.json"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan(src):
    groups = {}
    for name in src.namelist():
        if name.lower().endswith(".wptt"):
            writer, page = Path(name).stem.split("-P")
            groups.setdefault(int(writer), []).append((int(page), name))
    ids = np.random.default_rng(51327).permutation(sorted(groups))
    if len(ids) != 336 or min(map(len, groups.values())) < 3:
        raise ValueError("Unexpected WPTT set")
    return {
        k: [sorted(groups[int(i)]) for i in ids[a:b]]
        for k, a, b in [("train", 0, 216), ("dev", 216, 276), ("test", 276, 336)]
    }


def lines(data):
    off = struct.unpack_from("<I", data)[0]
    if (
        data[4:8] != b"WPTT"
        or data[off - 42 : off - 40] != b"GB"
        or data[off - 22 : off - 20] != b"\x02\x00"
    ):
        raise ValueError("Unknown WPTT header")

    def get(fmt):
        nonlocal off
        values = struct.unpack_from("<" + fmt, data, off)
        off += struct.calcsize("<" + fmt)
        return values[0] if len(values) == 1 else values

    start = off
    nbytes, page, count = get("III")
    strokes = []
    if start + nbytes != len(data):
        raise ValueError("Page length mismatch")
    for _ in range(count):
        n = get("H")
        strokes.append(np.frombuffer(data, "<i2", 2 * n, off).reshape(-1, 2))
        off += 4 * n
    for _ in range(get("H")):
        size = get("H")
        ids = np.frombuffer(data, "<u2", size, off)
        off += 2 * size
        n = get("H")
        raw = data[off : off + 2 * n]
        off += 2 * n
        if len(raw) != 2 * n:
            raise ValueError("Missing label bytes")
        text = [
            raw[i : i + 2].strip(b"\0").decode("gbk", errors="replace") for i in range(0, len(raw), 2)
        ]
        yield text, [strokes[i] for i in ids if len(strokes[i])]
    if off != len(data):
        raise ValueError("Trailing data")


def measure(text, strokes):
    han = sum(len(c) == 1 and "\u4e00" <= c <= "\u9fff" for c in text)
    if han < 8 or han < 0.8 * len(text) or not strokes:
        return
    pts = np.concatenate(strokes).astype("float64")
    x, y = pts.T
    span = np.ptp(x)
    if span < np.ptp(y) * 2 or span <= 0:
        return
    pitch = span / len(text)
    xc = x - x.mean()
    slope = (xc @ (y - y.mean())) / (xc @ xc)
    low, high = np.percentile(y - slope * xc, [2, 98])
    if not high > low:
        return
    broad = np.mean([(int(v[:, 0].max()) - int(v[:, 0].min())) > 0.85 * pitch for v in strokes])
    return np.array([pitch / (high - low), slope, len(strokes) / len(text), broad])


def collect(src, writers):
    supports = []
    queries = []
    counts = dict(writers=0, reference_lines=0, query_lines=0, skipped=0)
    for pages in writers:
        ref = []
        targets = []
        for j, (_, name) in enumerate(pages):
            selected = ref if j < 2 else targets
            for text, strokes in lines(src.read(name)):
                values = measure(text, strokes)
                if values is not None:
                    selected.append(values)
        if not ref or not targets:
            counts["skipped"] += 1
            continue
        counts["reference_lines"] += len(ref)
        counts["query_lines"] += len(targets)
        counts["writers"] += 1
        supports.append(np.median(np.stack(ref), 0))
        queries.append(np.stack(targets))
    if not supports:
        raise ValueError("No eligible writing lines")
    return np.stack(supports), queries, counts


def error(data, pred):
    return np.stack([np.abs(rows - p).mean(0) for rows, p in zip(data[1], pred, strict=True)])


def prepare():
    if LOCK.exists():
        raise FileExistsError("Locked experiment")
    TARGET.mkdir(exist_ok=True)
    if sha(ARCHIVE) != HASH:
        raise ValueError("Archive mismatch")
    with ZipFile(ARCHIVE) as z:
        groups = plan(z)
        train = collect(z, groups["train"])
        dev = collect(z, groups["dev"])
    center = np.median(train[0], 0)
    grid = np.arange(5) * 0.25
    candidates = np.stack([error(dev, center + (dev[0] - center) * a).mean(0) for a in grid])
    pick = grid[candidates.argmin(0)]
    lock = dict(
        code=sha(Path(__file__)),
        data=HASH,
        train=train[2],
        dev=dev[2],
        measures=MEASURES,
        center=center.tolist(),
        grid=grid.tolist(),
        dev_error=candidates.tolist(),
        alpha=pick.tolist(),
    )
    with LOCK.open("x") as f:
        json.dump(lock, f, indent=2)
    print("Locked", sha(LOCK), train[2], dev[2], pick, flush=True)


def evaluate():
    if (TARGET / "report.json").exists():
        raise FileExistsError("Already evaluated")
    selected = json.loads(LOCK.read_text())
    if sha(Path(__file__)) != selected["code"] or sha(ARCHIVE) != selected["data"]:
        raise ValueError("Outdated selection")
    with ZipFile(ARCHIVE) as z:
        data = collect(z, plan(z)["test"])
    p = np.array(selected["center"])
    a = np.array(selected["alpha"])
    ref = data[0]
    preds = {
        "global": np.broadcast_to(p, ref.shape),
        "personal": p + a * (ref - p),
        "mismatch": p + a * (np.roll(ref, 1, axis=0) - p),
    }
    losses = {name: error(data, v) for name, v in preds.items()}
    samples = np.random.default_rng(51328).integers(0, len(ref), (5000, len(ref)))
    table = {}
    for j, key in enumerate(MEASURES):
        delta = (losses["personal"] - losses["global"])[:, j]
        table[key] = {k: float(v[:, j].mean()) for k, v in losses.items()}
        table[key].update(
            difference=float(delta.mean()),
            ci95=np.quantile(delta[samples].mean(1), [0.025, 0.975]).tolist(),
            improved=int((delta < 0).sum()),
        )
    report = dict(
        locked=sha(LOCK), train=selected["train"], dev=selected["dev"], test=data[2], metrics=table
    )
    with (TARGET / "report.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["dev", "test"])
    a = p.parse_args()
    if a.action == "dev":
        prepare()
    else:
        evaluate()
