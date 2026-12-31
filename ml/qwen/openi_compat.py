"""Prepare a small OpenI update without replacing the original data or experiment."""

import ast
import inspect
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import openi_start as first
from openi_start import digest

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
CLOUD = ROOT / ".local/joins/cloud"
OUT = CLOUD / "prepared2"


def build():
    OUT.mkdir(exist_ok=True)
    proof = json.loads((CLOUD / "preflight.json").read_text())
    if len(proof["checks"]) != 6 or not all(proof["checks"].values()):
        raise ValueError("Missing preflight evidence")
    source = CLOUD / "ready/inktwin.zip"
    if (
        digest(source) != proof["package"]["bundle"]
        or digest(ROOT / "ml/a100-plan.md") != proof["protocol_sha"]
    ):
        raise ValueError("Experiment changed")
    with ZipFile(source) as z:
        plan = json.loads(z.read("manifest.json"))
        for name, sha in plan["files"].items():
            if name.startswith("ml/qwen/") and sha != digest(ROOT / name):
                raise ValueError("Source has changed " + name)
            if name.endswith(".py"):
                ast.parse(z.read(name), feature_version=(3, 9))
    spec = json.loads((CODE / "openi-compat.json").read_text())
    if len(spec) != 16:
        raise ValueError("Expected four packages per additional Python version")
    path = CLOUD / "runtime.zip"
    with ZipFile(path, "w") as z:
        for name, sha in sorted(spec.items()):
            p = CLOUD / "wheels-alt" / name
            if p.name != name or not name.endswith(".whl") or digest(p) != sha:
                raise ValueError("Invalid dependency " + name)
            with ZipFile(p) as whl:
                if whl.testzip() is not None:
                    raise ValueError("Corrupt wheel " + name)
            f = ZipInfo(name, date_time=(2026, 12, 31, 0, 0, 0))
            f.external_attr = 0o644 << 16
            z.writestr(f, p.read_bytes())
    block = "\n".join(
        [
            f'HASH = "{proof["package"]["bundle"]}"',
            f"HARD_SECONDS = {first.HARD_SECONDS}",
            f"TRAIN_SECONDS = {first.TRAIN_SECONDS}",
            inspect.getsource(first.digest),
            inspect.getsource(first.unpack).replace(
                "not target.is_relative_to(dest.resolve())", "dest.resolve() not in target.parents"
            ),
        ]
    )
    template = (CODE / "openi_runtime.py").read_text()
    script = template.replace(
        "from openi_start import HARD_SECONDS, TRAIN_SECONDS, HASH, digest, unpack", block
    ).replace("@RUNTIME_SHA256@", digest(path))
    if "from openi_start import" in script or proof["package"]["bundle"] not in script:
        raise ValueError("Entry substitution failed")
    ast.parse(script, feature_version=(3, 8))
    main = OUT / "run2.py"
    main.write_text(script)
    members = [main]
    with path.open("rb") as f:
        while buf := f.read(8_000_000):
            part = OUT / f"runtime.zip.{len(members):03d}"
            part.write_bytes(buf)
            members.append(part)
    if set(OUT.glob("runtime.zip.*")) != set(members[1:]):
        raise ValueError("Unexpected extra parts")
    checks = dict(
        runtime=digest(path),
        bundle=proof["package"]["bundle"],
        files={p.name: digest(p) for p in members},
    )
    (CLOUD / "runtime-manifest.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks, flush=True)


if __name__ == "__main__":
    build()
