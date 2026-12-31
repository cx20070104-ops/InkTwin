"""Bounded, paired development trial for one A100. No test or user samples."""

from pathlib import Path
import argparse, json, time, gc, shutil
import numpy as np
import torch
from torch.nn import functional as F
from mathdata import CHARS
from mathstroke import Pen
from mathnet import Examples
from mathscore import assess, sha, write, Reader, legacy, subset
from mathfit import train, parser, load_run, RUNS
from cloud_tail import Capture, tokens, mounted, builder, miniature


def read(path):
    return json.loads(path.read_text())


def enough(result, threshold):
    return result["score"] < threshold and result["score"] + 0.001 < result["shuffle"]


def summarize(folder, name):
    records = read(folder / "rounds.json")
    best = read(folder / "best.json")
    good = best["selected"]
    row = records[good - 1 if good else -1]
    return dict(
        run=name,
        selected=good,
        rounds=len(records),
        accepted=sum(r["accepted"] for r in records),
        score=best["score"],
        metrics=row["metrics"] if good else None,
        parity=row["parity"],
        gradient_tensors=len(row["gradients"]),
        digest=best["sha256"],
    )


def archive(dest, folder):
    """Copy only accepted adapters and round diagnostics, never base-model weights."""
    dest.mkdir(exist_ok=True)
    for k in ("args.json", "best.json", "rounds.json"):
        shutil.copyfile(folder / k, dest / k)
    selected = read(folder / "best.json")["path"]
    for log in read(folder / "rounds.json"):
        name = "round-%02d" % log["round"]
        (dest / name).mkdir(exist_ok=True)
        for k in ["metrics.json", "glyphs.csv", "comparison.png"]:
            shutil.copyfile(folder / name / k, dest / name / k)
    if (folder / selected).stat().st_size > 32 * 2**20:
        raise ValueError("Unexpected checkpoint size")
    shutil.copyfile(folder / selected, dest / selected)
    if sha(dest / selected) != read(folder / "best.json")["sha256"]:
        raise ValueError("Checkpoint copy mismatch")


def run_trial(model_root, dest, seconds=3600, tiny=False):
    from transformers import Qwen3VLForConditionalGeneration

    start = time.monotonic()
    deadline = start + seconds
    torch.set_num_threads(3)
    torch.manual_seed(1931)
    device = "cpu" if tiny else "cuda"
    if tiny:
        cap = miniature()
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("Missing CUDA/BF16")
        props = torch.cuda.get_device_properties(0)
        if "A100" not in props.name or props.total_memory < 36 * 2**30:
            raise ValueError("Incorrect GPU allocation")
        print("GPU", props.name, torch.__version__, flush=True)
        base = mounted(model_root, min(deadline, start + 600))
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(base),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).model
        if len(model.language_model.layers) != 36 or model.language_model.norm.weight.numel() != 4096:
            raise ValueError("Wrong 8B architecture")
        cap = Capture(model.to(device).eval().requires_grad_(False), tokens(base / "tokenizer.json"))
        del model
    cap_device = cap.device
    engine = Pen(device)
    train_data = Examples("train", device).summaries(engine)
    dev = Examples("dev", device).summaries(engine)
    for d in [dev, train_data]:
        cap.features(d, min(deadline, start + 1300), batch=24 if tiny else 12)
        # Recompute the entire attended prefix for each selected example while training.
        d.residual = d.prefix
        del d.prefix
    cap.close()
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    factory = builder(cap)
    net = factory("joint", "8b").to(device)
    with torch.no_grad():
        for d in [train_data, dev]:
            cos = []
            for idx in torch.arange(len(d.images), device=device).split(16):
                h = net.qwen(d.residual[idx], d.attention[idx], False)
                cos.append(F.cosine_similarity(h, d.reference[idx], dim=-1).mean(1))
            values = torch.cat(cos)
            if not torch.isfinite(values).all() or float(values.min()) < 0.999:
                raise ValueError("Cached prefix disagrees with full Qwen")
            print("parity", d.part, float(values.mean()), float(values.min()), flush=True)
    del net
    fixed = engine(dev.query, subset(legacy(dev, engine), dev.query))
    truth = dev.target(torch.arange(len(dev.images), device=device), dev.query)
    ctl = assess(dev, fixed, truth, Reader(train_data))
    print("calibration", ctl["score"], "after", round(time.monotonic() - start), "sec", flush=True)
    report = dict(
        fixture=tiny,
        model="random-test-fixture" if tiny else "Qwen3-VL-8B-Instruct",
        support_sha={d.part: d.support_sha() for d in (train_data, dev)},
        legacy=ctl,
        runs=[],
        deadline_seconds=seconds,
        device=str(cap_device),
        status="training",
    )
    write(dest / "trial.json", report)

    def gate(folder, history, baseline):
        # The initial pair receives the same three-round opportunity to clear calibration.
        if not tiny and len(history) == 3:
            eligible = [r for r in history if r["accepted"] and enough(r["metrics"], ctl["score"])]
            if not eligible:
                print("stop short trial: no gain over calibration or mismatched references", flush=True)
                return False
        return True

    for seed in [6362] if tiny else [6362, 8107]:
        for kind in ("frozen", "joint"):
            name = ("fixture" if tiny else "bf16") + "-" + kind + "-" + str(seed)
            budget = deadline - time.monotonic()
            if budget < 60:
                raise TimeoutError("Too little time for another controlled run")
            args = parser().parse_args(
                [
                    "--run",
                    name,
                    "--kind",
                    kind,
                    "--model",
                    "8b",
                    "--device",
                    device,
                    "--batch",
                    "6" if tiny else "12",
                    "--queries",
                    "5" if tiny else "10",
                    "--steps",
                    "8" if tiny else "140",
                    "--rounds",
                    "2" if tiny else "12",
                    "--lr",
                    ".0025",
                    "--lora",
                    ".012",
                    "--seed",
                    str(seed),
                ]
            )
            best = train(
                args, factory=factory, examples=(train_data, dev), deadline=deadline, on_round=gate
            )
            row = summarize(RUNS / name, name)
            report["runs"].append(row)
            archive(dest / name, RUNS / name)
            report["seconds"] = round(time.monotonic() - start, 1)
            if not tiny:
                report["peak_gpu_mib"] = int(torch.cuda.max_memory_allocated() / 2**20)
            write(dest / "trial.json", report)
            if best["selected"] and kind == "joint":
                net, _, _ = load_run(name, device, factory)
                # Only training episodes are allowed in this portable distillation target.
                with torch.no_grad():
                    q = torch.arange(len(CHARS), device=device)
                    y = torch.cat(
                        [
                            net(train_data, idx, q.expand(len(idx), -1))
                            for idx in torch.arange(len(train_data.images), device=device).split(16)
                        ]
                    )
                    np.savez_compressed(
                        dest / name / "distill.npz",
                        support_sha=train_data.support_sha(),
                        delta=y.cpu().numpy(),
                        sha256=best["sha256"],
                    )
                del net
            print("completed", name, best, flush=True)
        a, b = report["runs"][-2:]
        if not tiny and not (
            a["selected"]
            and b["selected"]
            and enough(b["metrics"], min(ctl["score"], 0.15289359))
            and b["score"] < a["score"] - 0.0001
        ):
            report["status"] = "stopped after matched seed: no advantage over controls"
            break
    else:
        report["status"] = "completed"
    report["seconds"] = round(time.monotonic() - start, 1)
    write(dest / "trial.json", report)
    print("trial finished", report["status"], report["seconds"], "seconds", flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--seconds", type=int, default=3600, choices=range(120, 5401), metavar="SECONDS")
    p.add_argument("--fixture", action="store_true")
    args = p.parse_args()
    if not args.fixture and args.model_dir is None:
        p.error("--model-dir is required")
    args.output.mkdir(parents=True, exist_ok=True)
    run_trial(args.model_dir, args.output, args.seconds, args.fixture)
