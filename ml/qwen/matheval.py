"""Verify every decision, lock development choices and run one paired symbol audit."""

import argparse
import json
from pathlib import Path
import math
import numpy as np
import torch
from fetch import WORK
from mathdata import HERE, ROOT, SPEC, CHARS, rows, episodes
from mathfit import RUNS, choose, load_run
from mathnet import Examples
from mathstroke import Pen
from mathscore import Reader, assess, legacy, personalize, predict, sha, subset, write
from mathweb import audit, paired

LOCK = HERE / "selection.json"
SEEDS = (6362, 8107)
FAMILIES = (
    ["s-4b-" + k for k in ("student", "joint", "frozen", "vision")]
    + ["s-8b4-" + k for k in ("joint", "frozen", "vision")]
    + ["v2-smooth", "v2-contrast", "v2-distill", "v2-8b4-distill"]
)
SOURCES = (
    [
        f"ml/qwen/{x}.py"
        for x in (
            "mathdata",
            "mathnet",
            "mathstroke",
            "mathfit",
            "mathscore",
            "mathweb",
            "mathcanvas",
            "math_writers",
            "inkdata",
            "matheval",
            "math8mlx",
            "network",
            "corpus",
            "encode",
        )
    ]
    + ["src/math/" + x + ".ts" for x in ("fit", "predict", "paths", "box", "draw")]
    + ["src/transfer.ts", "tests/math-model.mjs", "tests/math-pen.mjs"]
)


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(name, reload=True):
    folder = RUNS / name
    args = read(folder / "args.json")
    require(name == args["run"] and name.endswith(f"-{args['seed']}"), f"{name} config")
    records = read(folder / "rounds.json")
    base = read(folder / "base/metrics.json")
    settings = {k: args[k] for k in ("lr", "anchor", "mass", "contrast", "mentor")}
    best = base["score"]
    selected = stale = 0
    for i, r in enumerate(records, 1):
        msg = f"{name} round {i}"
        require(
            i <= args["rounds"] and stale < 4 and i == r["round"] and r["start_from"] == selected,
            msg + " bad rollback",
        )
        item = folder / f"round-{i:02d}"
        m = r["metrics"]
        require(m["count"] == 912 and m["faces"].keys() == base["faces"].keys(), msg + " wrong dev size")
        require(all(m[k] == v for k, v in read(item / "metrics.json").items()), msg + " stored score")
        require(
            all(
                (item / f).stat().st_size
                for f in ("comparison.png", "glyphs.csv", "model.pt", "predictions.npz")
            ),
            msg + " incomplete artifacts",
        )
        require(
            all(math.isfinite(x) for x in [m["score"], m["shuffle"], *r["train_loss"]]),
            msg + " nonfinite",
        )
        require(
            len(r["gradients"]) == (4 if args["kind"] in ("joint", "vision") else 0),
            msg + " gradient count",
        )
        require(
            all(math.isfinite(v) and v > 0 for v in r["gradients"].values()), msg + " missing gradients"
        )
        require(args["kind"] == "student" or r["parity"] >= 0.999, msg + " invalid replay")
        keep, after, reason = choose(m, base, best, settings)
        require(
            settings == r["params"]
            and (keep, after, reason) == (r["accepted"], r["next_params"], r["decision"]),
            msg + " decision",
        )
        if keep:
            selected, best, stale = i, m["score"], 0
        else:
            stale += 1
        settings = after
    require(len(records) == args["rounds"] or stale == 4, name + " unfinished")
    info = read(folder / "best.json")
    require(selected > 0 and info["selected"] == selected and info["score"] == best, name + " selection")
    require(
        info["path"] == f"round-{selected:02d}/model.pt"
        and info["sha256"] == sha(folder / info["path"]),
        name + " checkpoint digest",
    )
    if reload:
        net, _, _ = load_run(name, "cpu")
        engine = Pen()
        d = Examples("dev", "cpu", None if net.kind == "student" else net.model).summaries(engine)
        with np.load(folder / f"round-{selected:02d}/predictions.npz") as original:
            delta = float(np.max(np.abs(original["params"] - predict(net, d, engine).numpy())))
        require(math.isfinite(delta) and delta < 0.0001, f"{name} reload mismatch {delta}")
    metrics = records[selected - 1]["metrics"]
    return dict(
        **info,
        kind=args["kind"],
        model="student" if args["kind"] == "student" else args["model"],
        args_sha=sha(folder / "args.json"),
        history_sha=sha(folder / "rounds.json"),
        rounds=len(records),
        accepted=sum(x["accepted"] for x in records),
        steps=len(records) * args["steps"],
        shuffle=metrics["shuffle"],
        off=metrics.get("off"),
        hits=metrics["hits"],
        touches=metrics["touches"],
    )


def decisions(families, reload=True):
    runs = {}
    for family in families:
        for seed in SEEDS:
            name = family + "-" + str(seed)
            record = evidence(name, reload)
            runs[name] = record
            print(name, record["rounds"], record["selected"], round(record["score"], 6), flush=True)
    return runs


def inputs():
    files = (
        [ROOT / x for x in SOURCES]
        + [SPEC, WORK / "frozen-tail.npz"]
        + [HERE / (f + ".npz") for f in ("fields", "train", "dev", "8b4-train", "8b4-dev", "8b4-tail")]
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def release(result):
    a, b = [result["results"][k] for k in ("deployed", "calibrated")]
    return dict(
        paired_gain=result["deltas"]["calibrated"]["ci95"][1] < 0,
        references=a["score"] + 0.001 < result["results"]["mismatch"]["score"],
        labels=a["correct"] >= b["correct"] - 0.01,
        margins=a["touch"] <= b["touch"] + 0.01,
        all_groups=all(v <= b["groups"][k] * 1.01 for k, v in a["groups"].items()),
        parity=result["max_parameter_difference"] < 1e-5,
    )


def check_data(part):
    jobs = list(episodes(part))
    with np.load(HERE / f"{part}.npz") as bundle:
        for k, expected in zip(["face", "support", "valid", "query"], list(zip(*jobs))[:4]):
            require(np.array_equal(bundle[k], np.stack(expected)), part + " mismatch " + k)
        require(bundle["images"].shape == (len(jobs), len(CHARS), 48, 48), part + " invalid images")
    require(len({r["key"] for r in rows(part)}) == len(rows(part)), "Repeated typeface")
    others = {v for s in ("train", "dev", "test") if s != part for r in rows(s) for v in r["designers"]}
    require(all(others.isdisjoint(r["designers"]) for r in rows(part)), "Common designer across splits")


def lock(families):
    require(
        not LOCK.exists()
        and not any(
            (HERE / p).exists()
            for p in ["test.npz", "cache/test", "8b4-test.npz", "audit-test", "browser/test"]
        ),
        "Final split already initialized",
    )
    for part in ("train", "dev"):
        check_data(part)
    runs = decisions(families)
    candidates = [
        n
        for n, v in runs.items()
        if v["kind"] == "student" and v["score"] < min(0.18508445, v["shuffle"] - 0.001)
    ]
    web = min(candidates, key=lambda x: runs[x]["score"])
    out = HERE / "browser/dev" / web
    report = read(out / "report.json")
    require(
        report["part"] == "dev" and report["run"] == web and report["sha256"] == sha(out / "model.bin"),
        "Audit the selected student in Chrome first",
    )
    require(all(release(report).values()), "Development Canvas gate failed")
    spec = dict(
        families=families,
        runs=runs,
        inputs=inputs(),
        web=web,
        web_sha=report["sha256"],
        dev_report_sha=sha(out / "report.json"),
        acceptance="paired calibrated CI95 upper < 0, mismatch advantage > .001, each class <= 1.01x, KNN and edge regression <= .01, parity < 1e-5",
        bootstrap=dict(unit="typeface", samples=10000, seed=6392),
        test=dict(fonts=14, profiles=28, queries=1064),
    )
    with LOCK.open("x") as f:
        json.dump(spec, f, indent=2, allow_nan=False)
    print("locked", sha(LOCK), web, spec["web_sha"])


@torch.no_grad()
def evaluate(part, families, spec=None):
    out = HERE / ("audit-test" if part == "test" else f"audit-dev-{len(families) * len(SEEDS)}")
    require(not (out / "report.json").exists(), "Audit already recorded")
    if spec:
        require(
            spec["inputs"] == inputs() and spec["runs"] == decisions(spec["families"], False),
            "Selection changed",
        )
        families = spec["families"]
        web = spec["web"]
        require(
            sha(HERE / "browser/dev" / web / "report.json") == spec["dev_report_sha"],
            "Development report changed",
        )
    else:
        runs = decisions(families, False)
        web = min((n for n in runs if runs[n]["kind"] == "student"), key=lambda n: runs[n]["score"])
    check_data(part)
    engine = Pen()
    d = Examples(part, "cpu").summaries(engine)
    reader = Reader(Examples("train", "cpu"))
    q = d.query
    truth = d.target(torch.arange(len(q)), q)
    base = engine.base.expand(*q.shape, 7)
    fixed = engine(q, base)
    original = legacy(d, engine)
    stats = {}

    def add(name, params):
        stats[name] = assess(d, engine(q, params), truth, reader, out / name, fixed, params)
        print(
            name, round(stats[name]["score"], 6), stats[name]["hits"], stats[name]["touches"], flush=True
        )

    add("fixed", base)
    add("calibrated", subset(original, q))
    data = {k: Examples(part, "cpu", k).summaries(engine) for k in ("4b", "8b4")}
    for family in families:
        for seed in SEEDS:
            name = family + "-" + str(seed)
            net, _, best = load_run(name, "cpu")
            if spec:
                require(best["sha256"] == spec["runs"][name]["sha256"], "Selected weights changed")
            samples = d if net.kind == "student" else data[net.model]
            params = predict(net, samples, engine, all_symbols=True)
            add(name, subset(params, q))
            add(name + "-mismatch", predict(net, samples, engine, "shuffle"))
            if net.kind in ("vision", "joint"):
                add(name + "-off", predict(net, samples, engine, "off"))
            if name == web:
                live, used = personalize(d, engine, original, params)
                add("personalized", subset(live, q))
            del net
    effects = {}
    for model in ("4b", "8b4"):
        for seed in SEEDS:
            joint = f"s-{model}-joint-{seed}"
            for comp in [
                f"s-{model}-frozen-{seed}",
                f"s-4b-student-{seed}",
                joint + "-off",
                joint + "-mismatch",
            ]:
                effects[joint + " vs " + comp] = paired(stats[joint], stats[comp])
    for name in [web, "personalized"]:
        effects[name + " vs calibrated"] = paired(stats[name], stats["calibrated"])
    for family in families:
        if "distill" in family:
            for seed in SEEDS:
                name = f"{family}-{seed}"
                control = f"v2-smooth-{seed}"
                effects[name + " vs " + control] = paired(stats[name], stats[control])
    write(
        out / "report.json",
        dict(
            part=part,
            lock=sha(LOCK) if spec else None,
            web=web,
            profiles=len(q),
            used=int(used.sum()),
            results=stats,
            effects=effects,
        ),
    )


def check_web():
    spec = read(LOCK)
    require(spec["inputs"] == inputs(), "Frozen code or data changed")
    web = spec["web"]
    require(evidence(web) == spec["runs"][web], "Model changed")
    check_data("test")
    dest = HERE / "browser/test" / web
    require(not (dest / "report.json").exists(), "Canvas results already recorded")
    result = audit("test", web)
    require(
        result["sha256"] == spec["web_sha"]
        and result["results"]["deployed"]["count"] == spec["test"]["queries"],
        "Unexpected model or test",
    )
    gates = release(result)
    write(
        dest / "release.json",
        dict(
            sha256=result["sha256"],
            lock=sha(LOCK),
            report_sha=sha(dest / "report.json"),
            gates=gates,
            eligible=all(gates.values()),
        ),
    )
    print("Canvas release", gates)


if __name__ == "__main__":
    torch.set_num_threads(3)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["dev", "verify", "lock", "test", "browser"])
    p.add_argument("--add-cloud-student", action="store_true")
    args = p.parse_args()
    families = FAMILIES + (["v3-bf16-distill"] if args.add_cloud_student else [])
    if args.action == "verify":
        decisions(families)
    elif args.action == "lock":
        lock(families)
    elif args.action == "browser":
        check_web()
    else:
        evaluate(args.action, families, read(LOCK) if args.action == "test" else None)
