"""An offline 4-bit size control. Shares tokenization with the local 4B model."""

from concurrent.futures import ThreadPoolExecutor
import time, argparse, shutil
import numpy as np
import hashlib, subprocess, json
from fetch import ROOT

WEIGHTS = ROOT / ".local/joins/mlx8"
REV = "defcdea7cc7a4b0858fea563cbbce171d328e457"
HUB = "https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit/resolve/" + REV + "/"
MODEL_FILES = {
    "config.json": "cb750ae5688f3df07b110381d3dd54a7f2bfa9ec5175ae11e41305b516f3059a",
    "tokenizer_config.json": "81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5",
    "preprocessor_config.json": "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5",
    "generation_config.json": "8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44",
    "model.safetensors.index.json": "520b2e05079402e9468a8701d03d1154d14b2599593afb6effa7fb60c1bff070",
    "model-00001-of-00002.safetensors": "7c637158b2203e321d83596d3661f33b7b98a72beddfaaaa0eddc512acbdd1fb",
    "model-00002-of-00002.safetensors": "77190cd1dcf244522869bf923558340112b26d7db2ef3692f88407dd9b33c25d",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def segments(name, part, size, workers=3):
    # Never truncate successful ranges on a transient network failure.
    chunk = 64 * 2**20
    chunks = WEIGHTS / (name + ".parts")
    chunks.mkdir(exist_ok=True)
    if part.exists() and part.stat().st_size == size:
        return
    if part.exists() and not (chunks / "0000").exists():
        with part.open("rb") as f:
            for idx in range(part.stat().st_size // chunk):
                (chunks / f"{idx:04}").write_bytes(f.read(chunk))

    def get(idx):
        start = idx * chunk
        stop = min(size, start + chunk)
        path = chunks / f"{idx:04}"
        if path.exists() and path.stat().st_size == stop - start:
            return path
        tmp = path.with_suffix(".tmp")
        for trial in range(15):
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset >= stop - start:
                tmp.unlink()
                offset = 0
            sub = path.with_suffix(".chunk")
            run = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "240",
                    "--max-filesize",
                    str(stop - start - offset),
                    "--range",
                    f"{start + offset}-{stop - 1}",
                    "-w",
                    "%{http_code}",
                    "-o",
                    str(sub),
                    HUB + name,
                ],
                stdout=subprocess.PIPE,
            )
            if run.stdout == b"206" and sub.exists() and sub.stat().st_size <= stop - start - offset:
                with tmp.open("ab") as out, sub.open("rb") as f:
                    shutil.copyfileobj(f, out)
                sub.unlink()
            if tmp.exists() and tmp.stat().st_size == stop - start:
                tmp.replace(path)
                print("part", idx + 1, "of", (size + chunk - 1) // chunk, flush=True)
                return path
            time.sleep(min(45, 3 + trial * 4))
        raise ValueError(f"Failed to obtain part {idx}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(get, range((size + chunk - 1) // chunk)))
    with part.open("wb") as out:
        for p in parts:
            with p.open("rb") as f:
                shutil.copyfileobj(f, out)


def download(name):
    dest = WEIGHTS / name
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not dest.exists() and name == "model-00001-of-00002.safetensors":
        segments(name, tmp, 5353972197)
    elif not dest.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry-all-errors",
                "--retry",
                "3",
                "--max-time",
                "3600",
                "--connect-timeout",
                "25",
                "-C",
                "-",
                "-o",
                str(tmp),
                HUB + name,
            ],
            check=True,
        )
    path = dest if dest.exists() else tmp
    if name in MODEL_FILES:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_FILES[name]:
                raise ValueError("Digest mismatch for " + name)
    elif path.stat().st_size > 1024 * 1024 or not isinstance(json.loads(path.read_text()), dict):
        raise ValueError(name)
    if path != dest:
        tmp.replace(dest)
    print(name, dest.stat().st_size, flush=True)


def fetch_weights():
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, MODEL_FILES))


def encode(part, enc):
    from mathdata import SPEC, HERE, PROMPT

    with np.load(HERE / f"{part}.npz") as f:
        if f["spec"].item() != hashlib.sha256(SPEC.read_bytes()).hexdigest():
            raise ValueError("Unexpected corpus")
        idx = f["support"]
        data = f["images"][np.arange(len(idx))[:, None], idx]
    loc = HERE / "cache" / ("8b4-" + part)
    loc.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    r = []
    a = []
    h = []
    for i, ref in enumerate(data):
        key = hashlib.sha256((REV + PROMPT).encode() + ref.tobytes()).hexdigest()
        path = loc / f"{i:04}.npz"
        if not path.exists():
            rows = enc(ref.astype("f") / 255.0)
            if not all(np.isfinite(row).all() for row in rows):
                raise ValueError("Invalid states")
            with path.with_suffix(".tmp").open("wb") as out:
                np.savez(out, key=key, r=rows[0], a=rows[1], h=rows[2])
            path.with_suffix(".tmp").replace(path)
        with np.load(path) as f:
            if f["key"].item() != key:
                raise ValueError("Stale cache")
            r.append(f["r"])
            a.append(f["a"])
            h.append(f["h"])
        if not i or (i + 1) % 40 == 0 or i + 1 == len(data):
            print(
                part,
                i + 1,
                len(data),
                round(time.monotonic() - start, 2),
                "peak MiB",
                int(enc.mx.get_peak_memory() / 2**20),
                flush=True,
            )
    np.savez(
        HERE / f"8b4-{part}.npz",
        revision=REV,
        support_sha=hashlib.sha256(data.tobytes()).hexdigest(),
        residual=r,
        attention=a,
        reference=h,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["download", "encode", "final"], nargs="?", default="download")
    args = p.parse_args()
    fetch_weights()
    if args.action != "download":
        from encode import Encoder
        from mathdata import HERE, PROMPT

        if args.action == "final" and not (HERE / "selection.json").exists():
            raise ValueError("Lock selection first")
        encoder = Encoder(PROMPT, weights=WEIGHTS, vision_depth=27)
        if not (HERE / "8b4-tail.npz").exists():
            encoder.export_tail(destination=HERE / "8b4-tail.npz", revision=REV)
        for split in ["test"] if args.action == "final" else ["dev", "train"]:
            encode(split, encoder)
