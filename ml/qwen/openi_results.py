"""Offline integrity and decision audit of an OpenI paired trial, without loading checkpoints."""

import argparse, csv, io, json, math
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from mathdata import HERE, CHARS, rows
from mathfit import choose, RUNS
from mathscore import write, sha
from mathweb import paired

CLOUD = HERE.parent / "cloud"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_csv(data, m, expected):
    glyphs = list(csv.DictReader(io.StringIO(data.decode())))
    require(len(glyphs) == m["count"] == 912, "Development size")
    require([(r["font"], int(r["group"]), r["char"]) for r in glyphs] == expected, "Query drift")
    for key in ("score", "shape", "density", "ink", "correct", "touch"):
        samples = np.array([float(g[key]) for g in glyphs])
        require(np.isfinite(samples).all() and abs(samples.mean() - m[key]) < 2e-6, key + " mean")
    for g in glyphs:
        score = 0.52 * float(g["shape"]) + 0.40 * float(g["density"]) + 0.08 * float(g["ink"])
        require(abs(float(g["score"]) - score) < 2e-6, "Per-symbol error")
        require(g["read"] in CHARS and float(g["correct"]) == (g["read"] == g["char"]), "Label accuracy")
    for name, v in m["faces"].items():
        values = [float(g["score"]) for g in glyphs if g["font"] == name]
        require(len(values) == 76 and abs(np.mean(values) - v) < 2e-6, "Paired mean")
    require(
        sum(float(x["touch"]) for x in glyphs) == m["touches"]
        and sum(float(x["correct"]) for x in glyphs) == m["hits"],
        "Counts",
    )


def check(src, digest, fixture):
    require(len(digest) == 64 and sha(src) == digest, "Result archive hash differs from log")
    proof = json.loads((CLOUD / "runtime-manifest.json").read_text())
    data = json.loads((CLOUD / "preflight.json").read_text())["package"]["inputs"]
    base = json.loads((RUNS / "s-4b-student-6362/base/metrics.json").read_text())
    names = [r["key"] for r in rows("dev")]
    with np.load(HERE / "dev.npz") as spec:
        expected = [(names[i % 12], i // 12, CHARS[c]) for i, q in enumerate(spec["query"]) for c in q]
    outcomes = []
    with ZipFile(src) as z:
        require(
            len(set(z.namelist())) == len(z.namelist())
            and sum(x.file_size for x in z.infolist()) < 256 * 2**20,
            "Unexpected archive size",
        )

        def read(name):
            return json.loads(z.read(name))

        job, trial = read("job.json"), read("trial.json")
        require(job["fixture"] == trial["fixture"] == fixture, "Wrong mode")
        require(
            job["inputs"] == data and all(job[k] == proof[k] for k in ("bundle", "runtime")),
            "Payload drift",
        )
        require(trial["support_sha"] == {k: v["support_sha"] for k, v in data.items()}, "Support drift")
        require(
            job["hard_seconds"] == 4500
            and job["seconds"] <= 4500
            and trial["seconds"] <= trial["deadline_seconds"] <= 3600,
            "Time budget",
        )
        require(
            job["status"] == trial["status"] and len(job["runs"]) == len(trial["runs"]) in (2, 4),
            "Missing control",
        )
        if not fixture:
            require(
                "A100" in job["environment"]["gpu"]
                and trial["device"].startswith("cuda")
                and trial["model"] == "Qwen3-VL-8B-Instruct",
                "Unexpected model or hardware",
            )
        require(abs(trial["legacy"]["score"] - 0.18508445) < 5e-5, "Baseline changed")
        allowed = {"job.json", "trial.json"}
        for i, row in enumerate(trial["runs"]):
            kind = ("frozen", "joint")[i % 2]
            seed = (6362, 8107)[i // 2]
            name = ("fixture" if fixture else "bf16") + "-" + kind + "-" + str(seed)
            require(
                row["run"] == name and all(row[k] == v for k, v in job["runs"][i].items()),
                "Run mismatch",
            )

            def get(key):
                allowed.add(name + "/" + key)
                return z.read(name + "/" + key)

            args, best, history = [json.loads(get(k + ".json")) for k in ("args", "best", "rounds")]
            require(
                args["seed"] == seed
                and args["kind"] == kind
                and args["model"] == "8b"
                and args["run"] == name,
                "Arguments",
            )
            require(
                args["steps"] == (8 if fixture else 140) and args["rounds"] == (2 if fixture else 12),
                "Unexpected duration",
            )
            same = {k: v for k, v in args.items() if k not in ("run", "kind")}
            if i % 2:
                require(same == prior, "Unpaired hyperparameters")
            prior = same
            require(
                len(history) == row["rounds"] and row["accepted"] == sum(r["accepted"] for r in history),
                "History length",
            )
            current = {k: args[k] for k in ("lr", "anchor", "mass", "contrast", "mentor")}
            score, selected, stale, early = base["score"], 0, 0, False
            for n, r in enumerate(history, 1):
                msg = name + " round " + str(n)
                folder = f"round-{n:02}/"
                require(
                    r["round"] == n
                    and r["start_from"] == selected
                    and n <= args["rounds"]
                    and stale < 4
                    and not early,
                    msg + " rollback",
                )
                m = r["metrics"]
                require(
                    all(m[k] == v for k, v in json.loads(get(folder + "metrics.json")).items()),
                    msg + " metrics",
                )
                check_csv(get(folder + "glyphs.csv"), m, expected)
                require(
                    get(folder + "comparison.png").startswith(b"\x89PNG\r\n\x1a\n"),
                    msg + " missing preview",
                )
                require(
                    len(r["gradients"]) == row["gradient_tensors"] == 24 * (i % 2)
                    and all(math.isfinite(x) and x > 0 for x in r["gradients"].values()),
                    msg + " gradients",
                )
                require(
                    r["parity"] >= 0.999
                    and all(math.isfinite(x) for x in [m["shuffle"], m.get("off", 0), *r["train_loss"]]),
                    msg + " replay",
                )
                keep, after, reason = choose(m, base, score, current)
                require(
                    (current, keep, after, reason)
                    == (r["params"], r["accepted"], r["next_params"], r["decision"]),
                    msg + " selection",
                )
                if keep:
                    score, selected, stale = m["score"], n, 0
                else:
                    stale += 1
                current = after
                if n == 3 and not fixture:
                    early = not any(
                        h["accepted"]
                        and h["metrics"]["score"]
                        < min(trial["legacy"]["score"], h["metrics"]["shuffle"] - 0.001)
                        for h in history[:3]
                    )
            require(stale == 4 or early or len(history) == args["rounds"], name + " unfinished")
            require(
                best["selected"] == row["selected"] == selected
                and abs(best["score"] - score) < 1e-6
                and row["score"] == best["score"],
                name + " selected",
            )
            require(
                row["metrics"] == (history[selected - 1]["metrics"] if selected else None),
                name + " summary",
            )
            path = f"round-{selected:02}/model.pt" if selected else "initial.pt"
            require(
                path == best["path"]
                and sha256(get(path)).hexdigest() == best["sha256"] == row["digest"],
                name + " checkpoint",
            )
            if kind == "joint" and selected:
                with np.load(io.BytesIO(get("distill.npz")), allow_pickle=False) as teacher:
                    require(
                        teacher["sha256"].item() == row["digest"]
                        and teacher["support_sha"].item() == data["train"]["support_sha"],
                        "Teacher key",
                    )
                    delta = teacher["delta"]
                    require(
                        delta.shape == (720, 62, 7)
                        and np.isfinite(delta).all()
                        and np.max(np.abs(delta)) <= 1,
                        "Teacher shape",
                    )
            if kind == "joint":
                a, b = trial["runs"][i - 1], row
                win = bool(
                    a["selected"]
                    and b["selected"]
                    and b["score"]
                    < min(
                        0.15289359,
                        trial["legacy"]["score"],
                        a["score"] - 0.0001,
                        b["metrics"]["shuffle"] - 0.001,
                    )
                )
                outcomes.append(
                    dict(
                        seed=seed,
                        passes=win,
                        joint_minus_frozen=paired(b["metrics"], a["metrics"])
                        if a["selected"] and b["selected"]
                        else None,
                    )
                )
        require(set(z.namelist()) == allowed, "Unlisted result files")
        if not fixture:
            require((len(outcomes) == 2) == outcomes[0]["passes"], "Second seed gate")
            require((trial["status"] == "completed") == outcomes[-1]["passes"], "Stop status")
    return dict(
        archive_sha=digest,
        fixture=fixture,
        paired=outcomes,
        eligible_for_distillation=not fixture and all(x["passes"] for x in outcomes),
        trial=trial,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", required=True, help="SHA-256 reported by the running job")
    p.add_argument("--fixture", action="store_true")
    args = p.parse_args()
    report = check(args.archive, args.sha256, args.fixture)
    write(args.archive.with_suffix(".audit.json"), report)
    print("Verified", report["paired"], "distill", report["eligible_for_distillation"])
