"""Offline OpenI entry point built by openi_compat.py. Keep the original trial immutable."""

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
from zipfile import ZIP_DEFLATED, ZipFile

from openi_start import HARD_SECONDS, TRAIN_SECONDS, HASH, digest, unpack

EXTRA = "@RUNTIME_SHA256@"
VERSIONS = (39, 310, 311, 312, 313)
PROBE = """
import sys, json, platform
v = int('%d%d' % sys.version_info[:2])
print('Python candidate', platform.python_version(), flush=True)
if v not in (39, 310, 311, 312, 313) or platform.machine() != 'x86_64':
    sys.exit(2)
import torch, pip
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    sys.exit(3)
gpu = torch.cuda.get_device_properties(0)
if 'A100' not in gpu.name or gpu.total_memory < 36*2**30:
    sys.exit(4)
import numpy as np
if not torch.equal(torch.from_numpy(np.ones(1)).cuda().cpu(), torch.ones(1)):
    sys.exit(5)
print(json.dumps(dict(python=v, torch=torch.__version__, numpy=np.__version__,
    cuda=torch.version.cuda, gpu=gpu.name, pip=pip.__version__)))
"""

# Only tensor inputs are used. Older base images can include unrelated optional
# binary packages built for another Torch/NumPy version. Keep these imports out
# of the dedicated, offline child process and leave the platform untouched.
CHILD = """
import sys, runpy, os
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
import transformers
from transformers.utils import import_utils
for name in ('torchvision', 'librosa', 'scipy', 'sklearn', 'cv2', 'torchaudio'):
    setattr(import_utils, '_' + name + '_available', False)
from transformers import Qwen3VLForConditionalGeneration
if transformers.__version__ != '4.57.3':
    raise RuntimeError('Unexpected transformers version')
print('Transformers', transformers.__version__, 'offline', flush=True)
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def interpreter(env):
    candidates = [sys.executable, shutil.which("python3"), shutil.which("python")]
    for v in ("3.10", "3.11", "3.12", "3.9", "3.13"):
        candidates.append(shutil.which("python" + v))
    candidates.extend(["/opt/conda/bin/python", "/usr/local/bin/python3", "/usr/bin/python3"])
    visited = set()
    for exe in candidates:
        if not exe or not Path(exe).is_file() or str(Path(exe).resolve()) in visited:
            continue
        visited.add(str(Path(exe).resolve()))
        try:
            result = subprocess.run(
                [exe, "-c", PROBE], env=env, text=True, capture_output=True, timeout=45
            )
            if not result.returncode:
                config = json.loads(result.stdout.splitlines()[-1])
                print("Runtime", config, flush=True)
                return exe, config
            msg = [line for line in result.stdout.splitlines() if line.startswith("Python candidate")]
            print(
                "Rejected runtime",
                msg,
                "exit",
                result.returncode,
                result.stderr.splitlines()[-1:][0:1],
                flush=True,
            )
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            print("Runtime unavailable", type(error).__name__, flush=True)
    raise RuntimeError("No Python with compatible Torch, NumPy and A100 BF16")


def join(root, target, sha):
    parts = sorted(root.glob(target.name + ".[0-9][0-9][0-9]"))
    if not parts or any(p.suffix != ".%03d" % i for i, p in enumerate(parts, 1)):
        raise ValueError("Missing parts for " + target.name)
    with target.open("wb") as stream:
        for part in parts:
            with part.open("rb") as f:
                shutil.copyfileobj(f, stream)
    if digest(target) != sha:
        raise ValueError("Corrupt package " + target.name)


def packages(folder, version):
    if version not in VERSIONS:
        raise ValueError("Unexpected Python ABI")
    current = "-cp%d-cp%d-" % (version, version)
    files = sorted(p for p in folder.glob("*.whl") if not p.name.startswith("."))
    selected = [p for p in files if current in p.name or "-abi3-" in p.name or "-py3-none-" in p.name]
    names = {p.name.split("-")[0] for p in selected}
    count = 18 if version == 310 else 17
    if (
        len(selected) != count
        or len(names) != count
        or not {"regex", "pillow", "pyyaml", "charset_normalizer"} <= names
    ):
        raise ValueError("Incomplete binary dependencies")
    return selected


def unpack_extra(src, folder):
    with ZipFile(src) as z:
        if len(z.namelist()) != 16:
            raise ValueError("Runtime file count")
        for name in z.namelist():
            if Path(name).name != name or not name.endswith(".whl") or (folder / name).exists():
                raise ValueError("Unexpected runtime dependency")
            z.extract(name, folder)
    for v in VERSIONS:
        packages(folder, v)


def publish(source, output):
    target = output / "inktwin-results.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for f in sorted(source.rglob("*")):
            if (
                f.is_file()
                and not f.name.startswith(".")
                and f.suffix in (".csv", ".json", ".pt", ".npz", ".png")
            ):
                if f.is_symlink() or f.stat().st_size > 32 * 2**20:
                    raise ValueError("Unexpected output")
                z.write(f, str(f.relative_to(source)))
        z.write(output / "job.json", "job.json")
    with ZipFile(target) as z:
        if z.testzip() is not None or "trial.json" not in z.namelist():
            raise ValueError("Invalid results archive")
    shutil.copyfile(source / "trial.json", output / "trial.json")
    print("Results", target.stat().st_size, "sha256", digest(target), flush=True)


def run():
    fixture = "--fixture" in sys.argv
    started = time.monotonic()
    print("InkTwin launch", sys.version.split()[0], "fixture", fixture, flush=True)

    def expire(signum, frame):
        raise TimeoutError("OpenI time limit reached")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(HARD_SECONDS)
    root = Path(__file__).resolve().parent
    if fixture:
        output = root / "fixture-output"
    else:
        from c2net.context import prepare, upload_output

        ctx = prepare()
        output = Path(ctx.output_path)
        model = Path(ctx.pretrain_model_path)
        print(
            "Mounted model indices", len(list(model.rglob("model.safetensors.index.json"))), flush=True
        )
    output.mkdir(exist_ok=True, parents=True)
    report = output / "job.json"
    state = dict(
        fixture=fixture, bundle=HASH, runtime=EXTRA, hard_seconds=HARD_SECONDS, started=int(time.time())
    )

    def status(phase):
        state.update(status=phase, seconds=round(time.monotonic() - started, 1))
        report.write_text(json.dumps(state, indent=2))
        print("InkTwin", phase, state["seconds"], "s", flush=True)

    try:
        with tempfile.TemporaryDirectory(prefix="inktw-", dir=root if fixture else None) as tmp:
            base = Path(tmp)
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
            exe = sys.executable
            if not fixture:
                status("runtime probe")
                exe, state["environment"] = interpreter(env)
            status("checking packages")
            original = root.parent / "ready/parts" if fixture else root
            join(original, base / "inktwin.zip", HASH)
            meta = unpack(base / "inktwin.zip", base)
            state["inputs"] = meta["inputs"]
            join(root, base / "runtime.zip", EXTRA)
            unpack_extra(base / "runtime.zip", base / "wheels")
            if not fixture:
                status("offline dependencies")
                wheels = packages(base / "wheels", state["environment"]["python"])
                subprocess.run(
                    [
                        exe,
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--no-deps",
                        "--no-compile",
                        "--no-cache-dir",
                        "--target",
                        str(base / "deps"),
                        *map(str, wheels),
                    ],
                    cwd=base,
                    env=env,
                    check=True,
                    timeout=240,
                )
                env["PYTHONPATH"] = str(base / "deps") + os.pathsep + env.get("PYTHONPATH", "")
                # Print metadata for public model files only, including on validation errors.
                for index in model.rglob("model.safetensors.index.json"):
                    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
                        p = index.parent / name
                        if p.is_file() and p.stat().st_size < 10**7:
                            print("Model metadata", name, p.stat().st_size, digest(p), flush=True)
            seconds = min(TRAIN_SECONDS, int(started + HARD_SECONDS - time.monotonic()) - 180)
            if seconds < 120:
                raise TimeoutError("Too little time to train")
            status("running paired experiment")
            dest = base / "results"
            args = ["--fixture"] if fixture else ["--model-dir", str(model)]
            subprocess.run(
                [
                    exe,
                    "-u",
                    "-c",
                    CHILD,
                    str(base / "ml/qwen/cloud_train.py"),
                    "--output",
                    str(dest),
                    "--seconds",
                    str(seconds),
                    *args,
                ],
                cwd=base,
                env=env,
                check=True,
                timeout=seconds + 35,
            )
            result = json.loads((dest / "trial.json").read_text())
            if result["fixture"] != fixture or len(result["runs"]) not in (2, 4):
                raise ValueError("Matched trial incomplete")
            for part in ("train", "dev"):
                if result["support_sha"][part] != meta["inputs"][part]["support_sha"]:
                    raise ValueError("Reference order differs")
            for i, r in enumerate(result["runs"]):
                if r["gradient_tensors"] != [0, 24][i % 2] or r["parity"] < 0.999:
                    raise ValueError("Replay or gradients invalid")
            state["runs"] = [
                {k: r[k] for k in ("run", "selected", "rounds", "score", "digest")}
                for r in result["runs"]
            ]
            status(result["status"])
            publish(dest, output)
            if not fixture:
                upload_output()
                print("OpenI output handoff complete", flush=True)
    except BaseException as e:
        status("failed: " + type(e).__name__)
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    run()
