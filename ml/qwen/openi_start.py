# coding=utf-8
"""Entry point for the non-interactive GPU job. Built by openi_pack.py."""

import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

HASH = "@ARCHIVE_SHA256@"
HARD_SECONDS = 4500
TRAIN_SECONDS = 3600


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unpack(bundle, dest):
    if digest(bundle) != HASH:
        raise ValueError("Package checksum mismatch")
    with ZipFile(bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
        if sorted(z.namelist()) != sorted(["manifest.json", *manifest["files"]]):
            raise ValueError("Unexpected archive contents")
        for name, checksum in manifest["files"].items():
            target = (dest / name).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError("Invalid path")
            z.extract(name, dest)
            if digest(target) != checksum:
                raise ValueError("Failed integrity check " + name)
    return manifest


def run():
    fixture = "--fixture" in sys.argv
    started = time.monotonic()
    hard = started + HARD_SECONDS

    def expire(signum, frame):
        raise TimeoutError("OpenI time limit reached")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(HARD_SECONDS)
    root = Path(__file__).resolve().parent
    bundle = root / "inktwin.zip"
    if fixture:
        output = root / "fixture-output"
    else:
        if sys.version_info[:2] != (3, 10):
            raise ValueError("Select the Python 3.10, CUDA 12.4, torch 2.6 image")
        from c2net.context import prepare

        ctx = prepare()
        output = Path(ctx.output_path)
        model = Path(ctx.pretrain_model_path)
        if not bundle.exists() and not (root / "inktwin.zip.001").exists():
            choices = list(Path(ctx.dataset_path).rglob("inktwin.zip"))
            if len(choices) == 1:
                bundle = choices[0]
    output.mkdir(exist_ok=True, parents=True)
    report = output / "job.json"
    state = {
        "fixture": fixture,
        "bundle": HASH,
        "hard_seconds": HARD_SECONDS,
        "started": int(time.time()),
    }

    def status(phase):
        state.update(status=phase, seconds=round(time.monotonic() - started, 1))
        report.write_text(json.dumps(state, indent=2))
        print("InkTwin", phase, "elapsed", state["seconds"], "s", flush=True)

    try:
        status("checking package")
        with tempfile.TemporaryDirectory(prefix="inktw-", dir=root if fixture else None) as work:
            base = Path(work)
            if not bundle.is_file():
                bundle = base / "inktwin.zip"
                with bundle.open("wb") as out:
                    for part in sorted(root.glob("inktwin.zip.[0-9][0-9][0-9]")):
                        with part.open("rb") as f:
                            shutil.copyfileobj(f, out)
            meta = unpack(bundle, base)
            state["inputs"] = meta["inputs"]
            env = dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
                HF_HOME=str(base / "hf"),
                TMPDIR=str(base),
                TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="3",
                PIP_NO_INDEX="1",
                PIP_DISABLE_PIP_VERSION_CHECK="1",
            )
            if not fixture:
                status("offline dependencies")
                packages = sorted((base / "wheels").glob("*.whl"))
                if len(packages) != 18:
                    raise ValueError("Missing binary dependencies")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--no-deps",
                        "--no-compile",
                        "--no-cache-dir",
                        "--target",
                        str(base / "deps"),
                        *map(str, packages),
                    ],
                    cwd=base,
                    env=env,
                    check=True,
                    timeout=240,
                )
                env["PYTHONPATH"] = str(base / "deps")
            seconds = min(TRAIN_SECONDS, int(hard - time.monotonic()) - 90)
            if seconds < 120:
                raise TimeoutError("No budget for training")
            status("running paired experiment")
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(base / "ml/qwen/cloud_train.py"),
                    "--output",
                    str(output),
                    "--seconds",
                    str(seconds),
                    *(["--fixture"] if fixture else ["--model-dir", str(model)]),
                ],
                cwd=base,
                env=env,
                check=True,
                timeout=seconds + 35,
            )
            result = json.loads((output / "trial.json").read_text())
            if result["fixture"] != fixture or len(result["runs"]) < 2:
                raise ValueError("Matched trial incomplete")
            state["runs"] = [
                {k: r[k] for k in ["run", "selected", "rounds", "score", "digest"]}
                for r in result["runs"]
            ]
            status(result["status"])
    except BaseException as e:
        status("failed: " + type(e).__name__)
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    run()
