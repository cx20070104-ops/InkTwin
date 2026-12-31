"""Local evidence for the bounded GPU trial. Never submits a job or reads a test split."""

import argparse, hashlib, json, ast, io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from mathdata import HERE, CHARS, ROOT
from mathnet import Examples
from mathstroke import Pen, errors
from mathscore import sha, write, subset, legacy, Reader, assess, predict
from matheval import check_data, evidence, SEEDS, release
from mathfit import load_run

CLOUD = HERE.parent / "cloud"
READY = CLOUD / "ready"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def package():
    zpath = READY / "inktwin.zip"
    digest = sha(zpath)
    h = hashlib.sha256()
    for k in range(1, 9):
        h.update((READY / "parts" / f"inktwin.zip.{k:03d}").read_bytes())
    require(h.hexdigest() == digest, "Split files do not match archive")
    entry = Path(__file__).with_name("openi_start.py").read_text().replace("@ARCHIVE_SHA256@", digest)
    require(entry == (READY / "parts/train.py").read_text(), "Changed entry")
    ast.parse(entry, feature_version=(3, 10))
    job = json.loads((READY / "parts/fixture-output/job.json").read_text())
    trial = json.loads((READY / "parts/fixture-output/trial.json").read_text())
    require(
        job["fixture"]
        and job["bundle"] == digest
        and job["status"] == "completed"
        and job["hard_seconds"] == 4500,
        "Missing timed dry run",
    )
    require(
        trial["fixture"] and [r["gradient_tensors"] for r in trial["runs"]] == [0, 24],
        "Missing matched exercise",
    )
    with ZipFile(zpath) as z:
        manifest = json.loads(z.read("manifest.json"))
        allowed = set(manifest["files"]) | {"manifest.json"}
        require(len(allowed) == len(z.namelist()) and allowed == set(z.namelist()), "Unlisted files")
        require(set(manifest["inputs"]) == {"train", "dev"}, "Ineligible partition")
        for path, expected in manifest["files"].items():
            content = z.read(path)
            require(hashlib.sha256(content).hexdigest() == expected, "Archive integrity " + path)
            if path.startswith("ml/qwen/") or path.endswith("fields.npz"):
                require(sha(ROOT / path) == expected, "Unpacked source changed " + path)
            if path.endswith(".py"):
                ast.parse(content, feature_version=(3, 10))
            if path.endswith(".whl"):
                with ZipFile(io.BytesIO(content)) as wheel:
                    require(wheel.testzip() is None, "Wheel corruption")
        for part in ["dev", "train"]:
            check_data(part)
            d = Examples(part, "cpu")
            members = ("images", "face", "support", "valid", "query", "letters", "spec")
            with np.load(io.BytesIO(z.read(".local/joins/openfonts/" + part + ".npz"))) as remote:
                require(set(remote.files) == set(members), "Unexpected fields")
                with np.load(HERE / (part + ".npz")) as local:
                    require(all(np.array_equal(remote[k], local[k]) for k in members), "Corpus drift")
            require(
                d.support_sha() == manifest["inputs"][part]["support_sha"] == trial["support_sha"][part],
                "Reference drift",
            )
    return dict(
        bundle=digest,
        bytes=zpath.stat().st_size,
        entries=len(allowed),
        inputs=manifest["inputs"],
        dry_run_seconds=job["seconds"],
        fixture_gradients=[0, 24],
    )


def headroom():
    # Diagnostic only. Per-query optimization deliberately reads dev targets. No model,
    # targets, parameters or state from this calculation can be exported to training.
    pen = Pen()
    d = Examples("dev", "cpu").summaries(pen)
    reader = Reader(Examples("train", "cpu"))
    q = d.query
    target = d.target(torch.arange(len(q)), q)
    model, _, _ = load_run("v2-smooth-6362", "cpu")
    frozen = predict(model, d, pen)
    p = torch.nn.Parameter(((frozen - pen.base) / pen.span).clamp(-0.999, 0.999).atanh())
    opt = torch.optim.Adam([p], lr=0.075)

    def metric(params):
        return assess(d, pen(q, params), target, reader)

    valid = metric(subset(legacy(d, pen), q))
    student = metric(frozen)
    best = errors(pen(q, frozen), target)["score"].detach()
    for _ in range(32):
        opt.zero_grad(set_to_none=True)
        err = errors(pen(q, pen.parameters_for(p.tanh())), target)["score"]
        best = torch.minimum(best, err.detach())
        err.mean().backward()
        opt.step()
    require(torch.isfinite(best).all(), "Nonfinite diagnostic")
    individual = float(best.mean())
    return dict(
        calibration=valid["score"],
        student=student["score"],
        student_hits=student["hits"],
        queries=student["count"],
        target_visible_diagnostic=individual,
        remaining_geometric_gain=student["score"] - individual,
        note="Dev targets visible only in this diagnostic. This is not a prediction or an expected improvement.",
    )


def check():
    package_result = package()
    diagnostic = headroom()
    print(package_result, diagnostic, flush=True)
    write(CLOUD / "geometry.json", diagnostic)
    return package_result, diagnostic


def gate():
    pkg, diagnostic = check()
    records = {}
    for family in ["s-4b-", "s-8b4-"]:
        for kind in ["joint", "vision", "frozen"]:
            for seed in SEEDS:
                name = family + kind + "-" + str(seed)
                records[name] = evidence(name)
    for seed in SEEDS:
        for family in ("s-4b-student-", "v2-smooth-"):
            name = family + str(seed)
            records[name] = evidence(name)
    browser = json.loads((HERE / "browser/dev/v2-smooth-6362/report.json").read_text())
    differences = {}
    for model in ["4b", "8b4"]:
        for seed in SEEDS:
            a, b = [records[f"s-{model}-{kind}-{seed}"] for kind in ["joint", "frozen"]]
            differences[f"{model}-{seed}"] = dict(
                joint_vs_frozen=a["score"] - b["score"],
                joint_vs_disabled=a["score"] - a["off"],
                joint_vs_same_seed_light=a["score"] - records[f"s-4b-student-{seed}"]["score"],
                gain_vs_mismatch=a["shuffle"] - a["score"],
            )
    current = [records["s-8b4-joint-" + str(seed)] for seed in SEEDS]
    checks = dict(
        browser_fallback=all(release(browser).values()),
        unconstrained_room=diagnostic["remaining_geometric_gain"] > 0.005,
        beats_calibration=all(r["score"] < diagnostic["calibration"] - 0.001 for r in current),
        conditions_on_style=all(r["score"] + 0.001 < r["shuffle"] for r in current),
        controls_near_light=all(r["score"] < diagnostic["student"] + 0.01 for r in current),
        boundaries=all(r["touches"] == 0 for r in current),
    )
    report = dict(
        package=pkg,
        diagnostic=diagnostic,
        runs=records,
        paired=differences,
        checks=checks,
        status="eligible for one bounded matched trial" if all(checks.values()) else "hold",
        protocol_sha=sha(ROOT / "ml/a100-plan.md"),
    )
    write(CLOUD / "preflight.json", report)
    print(report["status"], checks, differences, flush=True)
    require(all(checks.values()), "Local evidence does not warrant this trial")


if __name__ == "__main__":
    torch.set_num_threads(3)
    p = argparse.ArgumentParser()
    p.add_argument("--geometry-only", action="store_true")
    if p.parse_args().geometry_only:
        check()
    else:
        gate()
