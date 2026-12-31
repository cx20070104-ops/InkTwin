"""Explicit public allowlist for OpenI. Verify every raster against the fixed OFL source."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
import hashlib, io, json
import numpy as np
from mathdata import ROOT, HERE, SPEC, CHARS, rows, episodes, pictures, fetch
from corpus import transform
from openi_start import digest

CODE = Path(__file__).resolve().parent
CLOUD = ROOT / ".local/joins/cloud"
SRC = (
    "cloud_train.py",
    "cloud_tail.py",
    "fetch.py",
    "network.py",
    "mathfit.py",
    "mathscore.py",
    "mathstroke.py",
    "mathnet.py",
    "mathdata.py",
    "math-fonts.json",
    "openi-model.json",
)


def checked_corpus(part):
    if part not in ("train", "dev"):
        raise ValueError("OpenI only accepts training and development data")
    for row in rows(part):
        fetch(row)
    tiles = pictures(part)
    jobs = list(episodes(part))
    face, support, valid, query, _ = map(np.stack, zip(*jobs))
    images = []
    for j, s, v, q, params in jobs:
        if len(set(np.r_[s, v, q])) != len(CHARS):
            raise ValueError("Unexpected symbol list")
        val = transform(tiles[j].astype("f") / 255.0, params)
        images.append(np.rint(val * 255).clip(0, 255).astype("uint8"))
    golden = dict(
        face=face,
        support=support,
        valid=valid,
        query=query,
        images=np.stack(images),
        letters=CHARS,
        spec=digest(SPEC),
    )
    with np.load(HERE / (part + ".npz")) as saved:
        for key, val in golden.items():
            if not np.array_equal(saved[key], val):
                raise ValueError("Unverified raster or split " + part + "/" + key)
    out = io.BytesIO()
    np.savez_compressed(out, **golden)
    support_bytes = golden["images"][np.arange(len(face))[:, None], support].tobytes()
    return out.getvalue(), dict(
        count=len(face), fonts=len(rows(part)), support_sha=hashlib.sha256(support_bytes).hexdigest()
    )


def build():
    out = CLOUD / "ready"
    out.mkdir(exist_ok=True)
    meta = dict(inputs={}, files={})
    bundle = out / "inktwin.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:

        def add(name, data):
            if name in meta["files"] or ".." in name or "._" in name:
                raise ValueError("Invalid archive path")
            info = ZipInfo(name, date_time=(2026, 12, 31, 0, 0, 0))
            info.external_attr = 0o644 << 16
            kind = ZIP_STORED if name.endswith((".whl", ".npz")) else ZIP_DEFLATED
            z.writestr(info, data, compress_type=kind)
            if name != "manifest.json":
                meta["files"][name] = hashlib.sha256(data).hexdigest()

        for key in SRC:
            add("ml/qwen/" + key, (CODE / key).read_bytes())
        for part in ("train", "dev"):
            data, metadata = checked_corpus(part)
            meta["inputs"][part] = metadata
            add(".local/joins/openfonts/" + part + ".npz", data)
            for row in rows(part):
                label = row["key"] + "-OFL.txt"
                add("licenses/" + label, (HERE / label).read_bytes())
            print(part, len(data), metadata, flush=True)
        add(".local/joins/openfonts/fields.npz", (HERE / "fields.npz").read_bytes())
        add("licenses/Qwen-Apache-2.0.txt", (ROOT / ".local/qwen/weights/LICENSE").read_bytes())
        wheels = sorted(p for p in (CLOUD / "wheels").glob("*.whl") if not p.name.startswith("."))
        expected = json.loads((CODE / "openi-wheels.json").read_text())
        if {p.name: digest(p) for p in wheels} != expected or len(wheels) != 18:
            raise ValueError("Incorrect wheelhouse")
        for file in wheels:
            add("wheels/" + file.name, file.read_bytes())
        add("manifest.json", json.dumps(meta, sort_keys=True, indent=2).encode())
    launch = (CODE / "openi_start.py").read_text().replace("@ARCHIVE_SHA256@", digest(bundle))
    (out / "train.py").write_text(launch)
    split = out / "parts"
    split.mkdir(exist_ok=True)
    (split / "train.py").write_text(launch)
    with bundle.open("rb") as stream:
        size = (bundle.stat().st_size + 7) // 8
        for i in range(8):
            (split / f"inktwin.zip.{i + 1:03}").write_bytes(stream.read(size))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(bundle.name, bundle.stat().st_size, digest(bundle), len(meta["files"]), "files", flush=True)


if __name__ == "__main__":
    build()
