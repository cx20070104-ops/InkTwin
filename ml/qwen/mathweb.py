"""Export, run and audit the small web model in Chrome with identical observations."""

import base64, json, subprocess, argparse
import torch
import numpy as np
from mathscore import sha, write, assess, Reader, subset, predict, shuffle
from mathstroke import Pen
from mathnet import Examples
from mathfit import load_run
from mathdata import HERE, ROOT, CHARS
from mathcanvas import render


def export(run, d, where):
    net, args, info = load_run(run, "cpu")
    if net.kind != "student" or info["selected"] == 0:
        raise ValueError("A selected student is required")
    raw = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
    if raw.size != 31575:
        raise ValueError("Unexpected number of parameters")
    np.concatenate([raw, d.shape.flatten().numpy()]).astype("<f4").tofile(where)
    return net


def paired(a, b):
    # One vote per typeface, shared query lists and paired resampling.
    x = np.array([v - b["faces"][k] for k, v in a["faces"].items()])
    samples = np.random.default_rng(6392).choice(x, (10000, len(x)), replace=True).mean(1)
    return dict(
        mean=float(x.mean()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        improved=int((x < 0).sum()),
        tied=int((x == 0).sum()),
        fonts=len(x),
    )


def audit(part, run):
    if part == "test":
        spec = json.loads((HERE / "selection.json").read_text())
        if run != spec["web"]:
            raise ValueError("Selection locked")
        if (HERE / "browser/test" / run / "report.json").exists():
            raise ValueError("The final browser audit is already complete")
    torch.set_num_threads(3)
    engine = Pen()
    d = Examples(part, "cpu").summaries(engine)
    train = Examples("train", "cpu")
    reader = Reader(train)
    out = HERE / "browser" / part / run
    out.mkdir(exist_ok=True, parents=True)
    path = HERE / "canvas"
    path.mkdir(exist_ok=True)
    net = export(run, d, path / "candidate.bin")
    packed = (path / "candidate.bin").read_bytes()
    if part == "test" and sha(path / "candidate.bin") != spec["web_sha"]:
        raise ValueError("Web model changed after the lock")
    (out / "model.bin").write_bytes(packed)
    observed = []
    for i, ids in enumerate(torch.cat([d.support, d.valid], 1)):
        if set(d.query[i].tolist()) & set(ids.tolist()):
            raise ValueError("Query leaked")
        observed.append(
            dict(
                ids=ids.tolist(),
                observed=base64.b64encode(d.images[i, ids].numpy().tobytes()).decode("ascii"),
            )
        )
    write(path / "observed.json", observed)
    subprocess.run(["node", "tests/math-model.mjs"], cwd=ROOT, check=True)
    rows = json.loads((path / "decisions.json").read_text())
    write(out / "decisions.json", rows)
    checked = torch.tensor([x["modelCheck"]["accepted"] for x in rows])
    original = torch.tensor([x["params"] for x in rows])[:, None].expand(-1, len(CHARS), -1)
    forecast = torch.tensor([x["individual"] for x in rows])
    expected = predict(net, d, engine, all_symbols=True)
    parity = float((forecast - expected).abs().max())
    if not np.isfinite(parity) or parity > 0.00001:
        raise ValueError(f"Web parameter mismatch {parity}")
    now = torch.where(checked[:, None, None], forecast, original)
    variants = {
        "fixed": engine.base.expand_as(now),
        "calibrated": original,
        "predicted": forecast,
        "deployed": now,
        "mismatch": now[shuffle(d)],
    }
    q = d.query
    params = torch.stack([subset(p, q) for p in variants.values()])
    canvas = render(q.repeat(len(variants), 1), params).chunk(len(variants))
    truth = d.target(torch.arange(len(rows)), q)
    stats = {}
    for i, (name, alpha) in enumerate(zip(variants, canvas)):
        stats[name] = assess(d, alpha, truth, reader, out / name, canvas[0], params[i])
        print(
            name, round(stats[name]["score"], 6), stats[name]["hits"], stats[name]["touches"], flush=True
        )
    report = dict(
        part=part,
        run=run,
        sha256=sha(out / "model.bin"),
        bytes=len(packed),
        profiles=len(rows),
        accepted=int(checked.sum()),
        max_parameter_difference=parity,
        results=stats,
        deltas={name: paired(stats["deployed"], s) for name, s in stats.items() if name != "deployed"},
    )
    write(out / "report.json", report)
    print("vs calibration", report["deltas"]["calibrated"], "parity", parity)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["dev", "test"])
    p.add_argument("run")
    args = p.parse_args()
    audit(args.part, args.run)
