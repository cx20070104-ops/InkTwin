"""Export a private data mount identical to the two splits in the offline job."""

import json
import hashlib
import io
import numpy as np
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED, ZipInfo
from mathdata import HERE, SPEC, episodes
from openi_start import digest

READY = HERE.parent / "cloud/ready"


def build(compact=False):
    src = READY / "inktwin.zip"
    target = READY / ("InkTwinSymbols72.zip" if compact else "InkTwinSymbols.zip")
    index = json.loads(SPEC.read_text())
    index["fonts"] = [v for v in index["fonts"] if v["split"] in ("train", "dev")]
    if len(index["fonts"]) != 72:
        raise ValueError("Unexpected font selection")
    metadata = dict(source="Google Fonts", revision=index["revision"], fonts=index["fonts"], files={})
    with ZipFile(src) as source, ZipFile(target, "w") as dest:
        manifest = json.loads(source.read("manifest.json"))

        def put(key, content):
            f = ZipInfo(key, date_time=(2026, 12, 31, 0, 0, 0))
            f.external_attr = 0o644 << 16
            dest.writestr(f, content, compress_type=ZIP_STORED if key.endswith("npz") else ZIP_DEFLATED)

        def copy(key, out):
            blob = source.read(key)
            sha = hashlib.sha256(blob).hexdigest()
            if manifest["files"][key] != sha:
                raise ValueError("Data mismatch")
            metadata["files"][out] = sha
            put(out, blob)

        for split, n in [("train", 60), ("dev", 12)]:
            srcname = ".local/joins/openfonts/" + split + ".npz"
            if not compact:
                copy(srcname, split + ".npz")
                continue
            # Keep the original raster for each face once, alongside the fixed augmentation recipe.
            # Training uses the byte-verified, pre-rendered expansion bundled with the job.
            from corpus import transform

            data = source.read(srcname)
            if hashlib.sha256(data).hexdigest() != manifest["files"][srcname]:
                raise ValueError("Wrong source")
            with np.load(io.BytesIO(data)) as srcdata:
                material = {k: srcdata[k] for k in srcdata.files if k != "images"}
                images = srcdata["images"]
            raw = images[:n]
            params = np.stack([item[-1] for item in episodes(split)])
            for i, (j, v) in enumerate(zip(material["face"], params, strict=True)):
                expected = (
                    np.rint(transform(raw[j].astype("f") / 255.0, v) * 255).clip(0, 255).astype("uint8")
                )
                if not np.array_equal(expected, images[i]):
                    raise ValueError("Reconstruction changed a training image")
            buf = io.BytesIO()
            np.savez_compressed(buf, tiles=raw, transform=params, **material)
            key = split + "-source.npz"
            put(key, buf.getvalue())
            metadata["files"][key] = hashlib.sha256(buf.getvalue()).hexdigest()
            metadata[split] = dict(
                expansion_sha256=manifest["files"][srcname],
                groups=len(images),
                reference_sha256=manifest["inputs"][split]["support_sha"],
            )
        for row in index["fonts"]:
            key = "licenses/" + row["key"] + "-OFL.txt"
            copy(key, key)
        put("manifest.json", json.dumps(metadata, indent=2, sort_keys=True).encode())
        put(
            "README.txt",
            b"InkTwin - reference-conditioned symbol rendering.\nRasterized samples of 72 OFL fonts from https://github.com/google/fonts\nThe sources and authors are in manifest.json, with the original notices in licenses/.\n60 fonts for training (12 groups each), 12 fonts for development (2 groups each).\nEach episode contains 16 support, 8 calibration and 38 disjoint query symbols.\nNo test images, user uploads or precomputed model representations.\n"
            + (
                b"Rebuild via ml/qwen/corpus.py transform on tiles[face] / 255 using each row of transform. The verified expansion is precomputed for offline training.\n"
                if compact
                else b""
            ),
        )
    with ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist()) == 76
    print(target.name, target.stat().st_size, digest(target))


if __name__ == "__main__":
    build(compact=True)
