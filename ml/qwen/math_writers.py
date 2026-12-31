"""Post-selection, local academic check of the OFL-trained web model on real paths.

Never writes writer-level scores, glyphs or weights to a public destination.
Only the 24 observations of a profile are exposed during browser calibration.
"""

import argparse, base64, io, json, subprocess, shutil
from pathlib import Path
from zipfile import ZipFile

import torch
import numpy as np
from mathdata import HERE, ROOT, CHARS
from mathnet import Examples
from mathscore import Reader, assess, sha, write, subset
from mathcanvas import render
from inkdata import decode, pixels

RESEARCH = HERE.parent / "research"
OUT = RESEARCH / "symbols"
ARCHIVE = RESEARCH / "Pot1.1Train.zip"
ORIGINAL = "5edd96404f2e954a1384ecdd1ae98f6b5753ce5918fecbf9f821fe538c1291ec"


def real_inputs():
    if sha(ARCHIVE) != ORIGINAL:
        raise ValueError("Unexpected academic archive")
    pages = []
    with ZipFile(ARCHIVE) as z:
        names = {Path(name).name: name for name in z.namelist()}
        for i in range(1001, 1241):
            data = decode(z.read(names[f"{i}.pot"]), set(CHARS))
            if len(data) != len(CHARS):
                continue
            pages.append(np.stack([pixels(data[c]) for c in CHARS]))
    return torch.from_numpy(np.stack(pages))


class Study:
    def __init__(self, images):
        self.n = len(images)
        self.names = [str(i) for i in range(self.n)]
        self.device = "cpu"
        rng = np.random.default_rng(6381)
        groups = np.stack([rng.permutation(len(CHARS)) for _ in range(2)])
        x = torch.tensor(groups).repeat_interleave(self.n, 0)
        self.support, self.valid, self.query = torch.split(x, [16, 8, 38], dim=1)
        self.ids = torch.cat([self.support, self.valid], dim=1)
        self.images = images.repeat(2, 1, 1, 1)
        if self.n < 2 or (self.images.flatten(2).amax(2) == 0).any():
            raise ValueError("No complete symbol profiles")
        for v in x:
            assert torch.equal(v.sort().values, torch.arange(62))

    def take(self, q):
        return self.images[torch.arange(len(q))[:, None], q].contiguous()


def browser_decisions(study, model):
    loc = OUT / "canvas"
    loc.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, loc / "candidate.bin")
    visible = [
        dict(ids=ids.tolist(), observed=base64.b64encode(ink.numpy().tobytes()).decode("ascii"))
        for ids, ink in zip(study.ids, study.take(study.ids), strict=True)
    ]
    write(loc / "observed.json", visible)
    subprocess.run(["node", "tests/math-model.mjs", "--research"], check=True, cwd=ROOT)
    rows = json.loads((loc / "decisions.json").read_text())
    if len(rows) != 2 * study.n:
        raise ValueError("Incomplete verification")
    accepted = torch.tensor([r["modelCheck"]["accepted"] for r in rows])
    before = torch.tensor([r["params"] for r in rows])[:, None].expand(-1, len(CHARS), -1)
    learn = torch.tensor([r["individual"] for r in rows])
    current = torch.where(accepted[:, None, None], learn, before)
    shift = torch.arange(len(rows)).view(2, -1).roll(1, 1).flatten()
    if not torch.equal(study.ids[shift], study.ids) or (shift == torch.arange(len(rows))).any():
        raise ValueError("Unpaired control")
    fixed = torch.tensor([0.056, 0.107, 1.0, -0.02, 1.0, 0.0, 0.0]).expand_as(before)
    return dict(
        fixed=fixed, calibrated=before, predicted=learn, deployed=current, mismatch=current[shift]
    ), int(accepted.sum())


def aggregate(study, variants):
    q = study.query
    truth = study.take(q).reshape(-1, 1, 48, 48).float() / 255.0
    reader = Reader(Examples("train", "cpu"))
    scores = {}

    # Split the nearest-neighbour check to bound memory on small machines.
    def small(im):
        return torch.cat([reader(piece) for piece in im.split(512)])

    for name, p in variants.items():
        param = subset(p, q)
        generated = render(q, param, research=True)
        scores[name] = assess(study, generated, truth, small)
        del generated
        print(name, round(scores[name]["score"], 6), scores[name]["hits"], flush=True)
    faces = {name: np.array(list(v.pop("faces").values())) for name, v in scores.items()}
    index = np.random.default_rng(6382).integers(0, study.n, (10000, study.n))
    effects = {}
    for name in ("fixed", "calibrated", "predicted", "mismatch"):
        delta = faces["deployed"] - faces[name]
        limits = np.quantile(delta[index].mean(1), [0.025, 0.975])
        effects[name] = dict(
            mean=float(delta.mean()),
            ci95=limits.tolist(),
            improved=int((delta < 0).sum()),
            tied=int((delta == 0).sum()),
            worse=int((delta > 0).sum()),
        )
    return scores, effects


def run(dry=False):
    torch.set_num_threads(3)
    out = OUT / ("exercise.json" if dry else "report.json")
    if dry:
        model = HERE / "browser/dev/v2-smooth-6362/model.bin"
        images = Examples("dev", "cpu").images[:4]
        lock = None
    else:
        from matheval import LOCK, inputs

        if out.exists():
            raise ValueError("Already evaluated")
        spec = json.loads(LOCK.read_text())
        lock = sha(LOCK)
        model = HERE / "browser/test" / spec["web"] / "model.bin"
        release = json.loads(model.with_name("release.json").read_text())
        if spec["inputs"] != inputs() or sha(model) != spec["web_sha"] or release["lock"] != lock:
            raise ValueError("The frozen browser audit must finish first")
        images = real_inputs()
    study = Study(images)
    try:
        variants, used = browser_decisions(study, model)
        scores, effects = aggregate(study, variants)
        result = dict(
            dry=dry,
            model=sha(model),
            lock=lock,
            archive=None if dry else ORIGINAL,
            writers=study.n,
            excluded=0 if dry else 240 - study.n,
            profiles=2 * study.n,
            accepted=used,
            split_seed=6381,
            bootstrap_seed=6382,
            draws=10000,
            unit="writer",
            results=scores,
            deltas=effects,
        )
        write(out, result)
        print("paired", effects["calibrated"])
    finally:
        # Do not retain observations or per-profile calibration in the audit folder.
        for name in ["observed.json", "decisions.json", "cases.json", "alpha.bin", "candidate.bin"]:
            (OUT / "canvas" / name).unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exercise", action="store_true")
    run(p.parse_args().exercise)
