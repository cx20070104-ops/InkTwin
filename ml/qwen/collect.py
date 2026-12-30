"""Rebuild the public experiment record from anonymous open-font runs.

Only run names below are included. No scanning of user inputs or uploads.
"""

import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image
from fetch import WORK, ROOT, REV

HERE = Path(__file__).resolve().parent
RUNS = ("teacher01", "teacher02", "frozen02", "teacher03", "frozen03", "teacher04", "student03")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))


def collect(dest):
    dest.mkdir(exist_ok=True, parents=True)
    baseline = read(WORK / "runs/teacher03/baseline.json")["transfer"]
    payload = dict(model_revision=REV, baseline=baseline, runs={})
    total = steps = accepted = lora = adapted_steps = 0
    for name in RUNS:
        folder = WORK / "runs" / name
        args, history, best = [read(folder / f"{k}.json") for k in ("args", "rounds", "best")]
        # The uncalibrated pen was the only implementation in the first run.
        args.setdefault("uncalibrated", name == "teacher01")
        args.setdefault("local", False)
        args.setdefault("paired", False)
        args.setdefault("lora_scale", 0.34)
        args.setdefault("distill", None)
        assert read(folder / "baseline.json")["transfer"] == baseline
        selected = max([r["round"] for r in history if r["accepted"]] + [0])
        assert best["path"] == (f"round-{selected:02}/model.pt" if selected else "initial.pt")
        for row in history:
            path = folder / ("round-%02d" % row["round"])
            assert row == read(path / "metrics.json")
            assert len((path / "glyphs.csv").read_text().splitlines()) == 289
            assert (path / "comparison.png").exists()
        payload["runs"][name] = dict(args=args, selected=selected, history=history)
        total += len(history)
        steps += len(history) * args["steps"]
        accepted += sum(row["accepted"] for row in history)
        if name.startswith("teacher"):
            lora += len(history)
            adapted_steps += len(history) * args["steps"]
    payload["totals"] = dict(
        rounds=total, steps=steps, accepted=accepted, lora_rounds=lora, lora_steps=adapted_steps
    )
    print(payload["totals"])
    save(dest / "rounds.json", payload)
    for path in (
        HERE / "weights/adapter.safetensors",
        HERE / "weights/head.safetensors",
        ROOT / "public/refine-v1.bin",
    ):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    for name in ["selected-dev", "heldout"]:
        folder = WORK / "evaluation" / name
        shutil.copyfile(folder / "metrics.json", dest / (name + ".json"))
        # Keep a compact web preview. Full PNGs stay in the local results folder.
        Image.open(folder / "comparison.png").save(
            dest / (name + ".jpg"), quality=92, optimize=True, subsampling=0
        )
    shutil.copyfile(WORK / "corpus/splits.json", dest / "splits.json")
    if (WORK / "evaluation/browser-112.json").is_file():
        shutil.copyfile(WORK / "evaluation/browser-112.json", dest / "browser-112.json")
    study = WORK / "independent/controls.json"
    if not study.is_file():
        study = WORK / "independent/aggregate.json"
    if study.is_file():
        summary = read(study)
        rows = summary.pop("records")
        summary["selected_episodes"] = sum(r["selected"] > 0 for r in rows)
        summary["total_rounds"] = sum(r["rounds"] for r in rows)
        summary["transfer_char_overlap"] = sum(r["transfer_char_overlap"] for r in rows)
        summary["source"] = (
            "STUSTEECS Chinese MNIST, Dept. EECS, Southern Taiwan University of Science and Technology"
        )
        summary["license"] = (
            "CC BY-NC 4.0, noncommercial evaluation only, no user weights or images included"
        )
        save(dest / "writers.json", summary)


if __name__ == "__main__":
    collect(HERE / "results")
