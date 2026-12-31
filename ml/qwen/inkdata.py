"""Academic-only CASIA-OLHWDB 1.1 trajectory study. See ../connected-writing.md.

No downloads here. Put the official Pot1.1Train.zip and Pot1.1Test.zip in
.local/joins/research. Do not distribute the data, traces, or fitted weights.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile
import cv2
import numpy as np

from fetch import ROOT, REV

HERE = ROOT / ".local/joins/research"
HAN = "春天的风从哪里来我在纸上写下今日"
MATH = "27aexyEFkp+×=∩∈∧"
# Reserve operators as well as letters. A simple shuffle put integral, root
# and sum on the reference sheet and mostly Latin letters in the test set.
DEV_MATH = "39bvlGTq≥≠∮←∏∥∽⊕"
TEST_MATH = "16mfdtIRHzNV∫∑√∞±≤≈⊥∝∪÷→"
SYMBOLS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-=<>/()±×÷∧∨∑∏∪∩∈√⊥∥⊙∫∮≡≌≈∽∝≠≤≥∞∵∴→←↑↓⊕"
assert len(HAN) == len(MATH) == len(set(MATH)) == 16
assert set(MATH) <= set(SYMBOLS)


def plan():
    # The GB2312-80 level-one subset is a specification, independent of the samples.
    han = [
        bytes((a, b)).decode("gb2312", errors="ignore") for a in range(176, 216) for b in range(161, 255)
    ]
    rng = np.random.default_rng(31742)
    chinese = "".join(rng.permutation(sorted(set(han) - set(HAN) - {""})))
    other = "".join(rng.permutation(sorted(set(SYMBOLS) - set(MATH + DEV_MATH + TEST_MATH))))
    assert (
        len(set(MATH + DEV_MATH + TEST_MATH + other))
        == len(MATH + DEV_MATH + TEST_MATH + other)
        == len(SYMBOLS)
    )
    assert len(chinese) == 3755 - len(HAN)
    writers = rng.permutation(np.arange(1001, 1241)).tolist()
    split = {
        "gallery": {"writers": writers[:64]},
        "train": {"writers": writers[64:208], "han": chinese[:384], "math": other},
        "dev": {"writers": writers[208:], "han": chinese[384:432], "math": DEV_MATH},
        "test": {"writers": list(range(1241, 1301)), "han": chinese[432:496], "math": TEST_MATH},
    }
    return dict(support=HAN + MATH, **split)


def labels(part):
    data = plan()
    return data[part]["han"] + data[part]["math"]


def decode(data, wanted):
    offset, items = 0, {}
    while offset < len(data):
        size, code, n = struct.unpack_from("<HIH", data, offset)
        if size < 16 or size % 4 or offset + size > len(data):
            raise ValueError("Invalid POT length")
        char = code.to_bytes(4, "big").strip(b"\0").decode("gbk", errors="replace")
        start = offset + 8
        offset += size
        if char not in wanted or char in items:
            continue
        a = np.frombuffer(data, dtype="<i2", count=(size - 8) // 2, offset=start).reshape(-1, 2)
        if tuple(a[-1]) != (-1, -1):
            raise ValueError("Missing POT terminator")
        cuts = np.flatnonzero(a[:-1, 0] == -1)
        if len(cuts) != n or not n or not np.all(a[cuts, 1] == 0) or cuts[-1] != len(a) - 2:
            continue
        # Store the pen-up bit on the last sample of each stroke. Never draw a
        # line to the next stroke, even where the endpoints almost coincide.
        valid = a[:-1, 0] != -1
        xy = a[:-1][valid].astype("f")
        stops = cuts - np.arange(len(cuts)) - 1
        if len(xy) < 2 or stops[0] < 0 or np.any(np.diff(stops) <= 0):
            continue
        low, high = xy.min(0), xy.max(0)
        span = max(high - low)
        if span < 3 or np.any(low < 0):
            continue
        xy = (xy - (low + high) * 0.5) * (34.0 / span)
        point = np.zeros((len(xy), 3), dtype="f")
        point[:, :2] = xy
        point[stops, 2] = 1
        items[char] = point
    return items


def pixels(trajectory, width=1.75):
    # Rasterize at 3x and downsample. Shape remains a function of the path.
    scale = 3
    coords = np.rint((trajectory[:, :2] + 23.5) * scale + 1).astype("int32")
    a = np.zeros((48 * scale, 48 * scale), dtype="uint8")
    starts = np.flatnonzero(trajectory[:, 2] > 0.5) + 1
    groups = np.split(coords, starts[:-1])
    # OpenCV renders isolated points only when duplicated.
    cv2.polylines(
        a,
        [s if len(s) > 1 else s.repeat(2, 0) for s in groups],
        False,
        255,
        round(width * scale) - 1,
        cv2.LINE_AA,
    )
    return cv2.resize(a, (48, 48), interpolation=cv2.INTER_AREA)


def read_job(args):
    part, writer, text = args
    archive = HERE / ("Pot1.1Test.zip" if part == "test" else "Pot1.1Train.zip")
    with ZipFile(archive) as z:
        member = next(s for s in z.namelist() if Path(s).name == str(writer) + ".pot")
        strokes = decode(z.read(member), set(text))
    paths = [strokes.get(c, np.empty((0, 3), "f")) for c in text]
    offsets = np.cumsum([0] + [len(x) for x in paths], dtype="int32")
    images = np.stack([pixels(t) if len(t) else np.zeros((48, 48), "uint8") for t in paths])
    total = np.stack([t[:, 2].sum() for t in paths]).astype("int16")
    return writer, images, total, np.concatenate(paths), offsets


def prepare(part):
    d = plan()
    if part == "gallery":
        text = "".join(labels(p) for p in ("train", "dev", "test"))
    else:
        text = labels(part)
    text = d["support"] + text
    assert len(text) == len(set(text))
    jobs = [(part, w, text) for w in d[part]["writers"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(read_job, jobs))
    writers, images, counts, paths, offsets = zip(*rows)
    counts = np.stack(counts)
    offsets = np.stack(offsets) + np.cumsum([0] + [len(x) for x in paths[:-1]], dtype="int32")[:, None]
    path = HERE / (part + ".npz")
    with path.with_suffix(".tmp").open("wb") as out:
        np.savez(
            out,
            writers=writers,
            chars=text,
            images=np.stack(images),
            counts=counts,
            points=np.concatenate(paths),
            offsets=offsets,
        )
    path.with_suffix(".tmp").replace(path)
    print(
        part,
        len(writers),
        len(text),
        "missing",
        int((counts == 0).sum()),
        "of which supports",
        int((counts[:, :32] == 0).sum()),
        flush=True,
    )
    # No label- or point-level results from the test set drive training.


def encode(part, encoder):
    t0 = time.monotonic()
    with np.load(HERE / (part + ".npz")) as f:
        sheets = f["images"][:, :32].astype("f") / 255
        assert f["chars"].item().startswith(HAN + MATH)
        writers = f["writers"]
    # Each domain has a separate reference sheet. A missing reference is
    # blank everywhere, never replaced with a query or another writer.
    folder = HERE / "features"
    folder.mkdir(exist_ok=True)
    for i, writer in enumerate(writers):
        p = folder / f"{writer}.npz"
        key = hashlib.sha256(REV.encode() + sheets[i].tobytes()).hexdigest()
        if p.exists():
            with np.load(p) as f:
                if key == f["key"].item():
                    continue
        outputs = [encoder(examples) for examples in np.split(sheets[i], 2)]
        r, a, h = (np.stack(x) for x in zip(*outputs))
        with p.with_suffix(".tmp").open("wb") as out:
            np.savez(out, residual=r, attention=a, reference=h, key=key)
        p.with_suffix(".tmp").replace(p)
        if (i + 1) % 10 == 0 or i + 1 == len(writers):
            print(part, "Qwen", i + 1, "/", len(writers), round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["plan", "prepare", "encode"])
    p.add_argument("--final", action="store_true", help="Run only after model selection is locked")
    args = p.parse_args()
    data = plan()
    path = HERE / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != data:
        raise RuntimeError("The fixed split changed")
    if not path.exists():
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    for key in ("train", "dev", "test"):
        print(key, len(data[key]["writers"]), len(data[key]["han"]), data[key]["math"], flush=True)
    parts = ["test"] if args.final else ["gallery", "train", "dev"]
    if args.action == "prepare":
        for part in parts:
            prepare(part)
    elif args.action == "encode":
        from encode import Encoder

        model = Encoder()
        for part in parts:
            if part != "gallery":
                encode(part, model)
