"""Compare fixed models, including no-LoRA and no-conditioning controls."""

import argparse
import json
import cv2
import numpy as np
import torch
from network import Teacher, calibrated_pen
from episodes import Episodes
from metrics import Evaluator, grid, summarize, save_csv
from fit import render, restore, score, json_file
from fetch import WORK


def load_teacher(run, device="cpu"):
    folder = WORK / "runs" / run
    args = json.loads((folder / "args.json").read_text())
    model = Teacher(calibrated=not args.get("uncalibrated", False), local=args.get("local", False))
    path = folder / json.loads((folder / "best.json").read_text())["path"]
    epoch = restore(path, model)
    if epoch == 0:
        raise ValueError("No accepted checkpoint for " + run)
    return model.to(device).eval()


def ci(delta, n_faces):
    # Resample characters as groups shared across faces. This interval does
    # not describe uncertainty over new writers.
    per_character = delta.reshape(n_faces, -1).mean(0)
    rng = np.random.default_rng(2026)
    boot = rng.choice(per_character, (5000, len(per_character))).mean(1)
    return [float(x) for x in np.percentile(boot, [2.5, 97.5])]


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    dest = WORK / "evaluation" / args.name
    dest.mkdir(parents=True, exist_ok=False)
    d = Episodes(args.split, args.device)
    batch = d.fixed()
    x = batch["query"].flatten(0, 1)
    y = batch["truth"]
    flow = batch["prior"].reshape(-1, 2, 6, 6)
    cal = calibrated_pen(batch["query"], flow, batch["weight"])
    results = dict(base=x, transfer=render(batch), calibration=render(batch, flow, cal))
    for run in args.teachers:
        model = load_teacher(run, args.device)
        for mode in ("full", "frozen", "shuffled", "zero") if run == args.teachers[0] else ("full",):
            key = run if mode == "full" else run + "_" + mode
            results[key] = render(batch, *model(batch, mode)[:2])
        del model
    if args.student:
        from distill import load_student

        student = load_student(args.student, args.device)
        results["student"] = render(batch, *student(batch)[:2])
    truth = y.cpu().numpy()
    evaluator = Evaluator(d.labels, truth)
    results["target"] = y
    results = {k: v.cpu().numpy() for k, v in results.items()}
    summary, raw = {}, {}
    for key, pred in results.items():
        values, recognized = evaluator.evaluate(pred)
        report = summarize(values, d.names)
        raw[key] = values
        if "transfer" in summary and key != "target":
            delta = values["density"] - raw["transfer"]["density"]
            report["relative_error"] = score(report["total"], summary["transfer"]["total"])
            report["density_delta_interval"] = ci(delta, len(set(d.names)))
            report["density_wins_over_transfer"] = int((delta < 0).sum())
        summary[key] = report
        save_csv(dest / (key + ".csv"), evaluator.labels, d.names, values, recognized)
        print(key, report.get("relative_error", "-"), report["total"], flush=True)
    json_file(dest / "metrics.json", dict(split=args.split, samples=len(y), methods=summary))
    groups = [
        ("基础字", results["base"]),
        ("Transfer", results["transfer"]),
        ("Qwen 微调", results[args.teachers[0]]),
    ]
    if args.student:
        groups.append(("浏览器模型", results["student"]))
    groups.append(("目标字", truth))
    grid(
        dest / "comparison.png",
        d,
        groups,
        "InkTwin    " + ("独立留出测试" if args.split == "test" else "验证集") + "   ·   同字对照",
    )
    np.savez(dest / "outputs.npz", **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--teachers", nargs="+", required=True)
    parser.add_argument("--student")
    evaluate(parser.parse_args())
