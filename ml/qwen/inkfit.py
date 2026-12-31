"""Academic trajectory experiments. Only the development writers select rounds."""

import argparse
import csv
import hashlib
import json
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from inkdata import HERE, pixels
from inkbank import Table, trace, load
from inknet import InkModel, TensorData, predict, content_prior
from inkmetrics import Recognition, assess, relative
from fit import checkpoint, restore, json_file
from fetch import FONTS


def vector(points, params):
    a, b, c, d, x, y = params
    transformed = points.copy()
    transformed[:, :2] = (
        points[:, :2] @ np.asarray([[1 + a, c], [b, 1 + d]], "f") + np.asarray([x, y], "f") * 23.5
    )
    return transformed


def render(d, which, coeff):
    images = np.empty_like(d.truth)
    j = np.arange(len(d.labels))
    counts = d.pcount[j, which]
    guide = d.guide[j, which]
    for i, k in np.ndindex(which.shape):
        idx = which[i, k]
        path = trace(d.gallery, d.candidate[k, idx], d.ci[k, idx])
        result = vector(path, coeff[i, k])
        if np.max(np.abs(result[:, :2])) > 22.4:
            # Preserve the complete stroke with a uniform, centered rescaling.
            result[:, :2] *= 22.4 / np.max(np.abs(result[:, :2]))
            from inkmetrics import resample

            guide[i, k] = resample(result)
        else:
            guide[i, k] = vector(guide[i, k], coeff[i, k])
        images[i, k] = pixels(result)
    return images, guide, counts


def comparison(out, d, images, title):
    # Fixed writers and positions, including failures. Keep these local only.
    support = load(d.part)["images"][:, :32]
    columns = 12
    canvas = Image.new("RGB", (148 + columns * 64, 70 + 4 * 270), "#f7f5ef")
    g = ImageDraw.Draw(canvas)

    def font(size):
        return ImageFont.truetype(str(FONTS / "wen.ttf"), size)

    g.text((18, 14), title, fill="#193f55", font=font(26))
    ids = np.r_[0:6, d.han : d.han + 6]
    for group, w in enumerate([0, 1, 2, 3]):
        rows = [
            (str(d.writers[w]) + " 参考", support[w, np.r_[0:6, 16:22]]),
            ("固定候选", d.prototype[ids, 0]),
            ("本轮生成", images[w, ids]),
            ("独立目标", d.truth[w, ids]),
        ]
        for i, (label, series) in enumerate(rows):
            y = 61 + 270 * group + i * 62
            g.text((19, y + 18), label, font=font(19), fill="#086257" if i == 2 else "#34495a")
            for k, a in enumerate(series):
                tile = Image.fromarray(255 - a).resize((59, 59), Image.Resampling.LANCZOS)
                canvas.paste(tile, (128 + 64 * k + (12 if k > 5 else 0), y))
    canvas.save(out / "comparison.png")


def audit(out, d, which, coeff, reader, title, base=None, draw=True):
    out.mkdir(exist_ok=True)
    images, paths, counts = render(d, which, coeff)
    report, metrics = assess(images, paths, counts, d, d.valid, reader)
    if base is not None:
        for key in ("han", "math"):
            report[key]["relative"] = relative(report[key], base[key])
        report["score"] = (report["han"]["relative"] + report["math"]["relative"]) / 2
    report["switch_rate"] = float((which[d.valid] != 0).mean())
    report["mean_deformation"] = float(np.abs(coeff[d.valid]).mean())
    if draw:
        comparison(out, d, images, title)
    np.savez_compressed(
        out / "predictions.npz",
        choice=which,
        transform=coeff,
        images=images,
        paths=paths,
        counts=counts,
        **metrics,
    )
    json_file(out / "metrics.json", report)
    with (out / "glyphs.csv").open("w", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "writer",
                "char",
                "domain",
                "candidate",
                "predicted_strokes",
                "true_strokes",
                *metrics.keys(),
            ]
        )
        for n, (i, j) in enumerate(zip(*np.where(d.valid))):
            writer.writerow(
                [
                    d.writers[i],
                    d.labels[j],
                    "han" if j < d.han else "math",
                    which[i, j],
                    int(counts[i, j]),
                    int(d.count[i, j]),
                    *[float(v[n]) for v in metrics.values()],
                ]
            )
    return report


def decide(target, base, best, settings):
    update = settings.copy()
    if target["han"]["correct"] < base["han"]["correct"]:
        reason = "汉字可读性下降"
        update["anchor"] *= 1.4
    elif max(target[k]["relative"] for k in ("han", "math")) > 1.006:
        reason = "单项综合误差超限"
        update["geometry"] *= 0.85
    elif any(
        target[k]["dtw"] > base[k]["dtw"] * 1.012 or target[k]["pen_mae"] > base[k]["pen_mae"] * 1.012
        for k in ("han", "math")
    ):
        reason = "笔段数或轨迹误差超限"
        update["geometry"] *= 0.8
    elif target["score"] >= best - 1e-5:
        reason = "综合误差未刷新"
    else:
        update["lr"] *= 0.90
        return True, update, "保留，下一轮细化轨迹"
    update["lr"] *= 0.63
    return False, update, reason + "，回退并降低学习率"


def baseline(dest, d, reader):
    return audit(
        dest / "base",
        d,
        np.zeros_like(d.count, dtype="int32"),
        np.zeros((*d.count.shape, 6), "f"),
        reader,
        "独立候选库  ·  固定基准",
    )


def train(args):
    start = time.monotonic()

    def log(*a):
        print(round(time.monotonic() - start, 1), *a, flush=True)

    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    dest = HERE / "runs" / args.run
    dest.mkdir(parents=True, exist_ok=False)
    json_file(dest / "args.json", vars(args))
    net = InkModel(args.kind, args.device)
    use = args.kind != "motion"
    train = TensorData(Table("train", use), args.device, training=True)
    d = Table("dev", use)
    dev = TensorData(d, args.device)
    guard = content_prior(d, args.device) if args.guard else None
    parity = net.calibrate(train)
    log(
        "Qwen parity" if use else "No Qwen",
        parity,
        "parameters",
        sum(p.numel() for p in net.parameters() if p.requires_grad),
    )
    groups = [
        {
            "params": [
                p
                for name, p in net.named_parameters()
                if not name.startswith("qwen.") and p.requires_grad
            ],
            "factor": 1.0,
        }
    ]
    lora = [p for k, p in net.named_parameters() if k.startswith("qwen.") and p.requires_grad]
    if lora:
        groups.append({"params": lora, "factor": args.lora})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.005)
    reader = Recognition()
    base = baseline(dest, d, reader)
    log("base", base)
    accepted = dest / "initial.pt"
    checkpoint(accepted, net, opt, 0)
    settings = {"lr": args.lr, "anchor": args.anchor, "geometry": args.geometry}
    stale = selected = 0
    best = 1.0
    history = []
    for epoch in range(1, args.rounds + 1):
        folder = dest / f"round-{epoch:02}"
        net.train()
        for g in opt.param_groups:
            g["lr"] = settings["lr"] * g["factor"]
        curve = []
        gradients = {}
        for i in range(args.steps):
            opt.zero_grad(set_to_none=True)
            losses = train.train_batch(net, rng, args.batch, args.queries, settings)
            losses[0].backward()
            if i == args.steps - 1:
                gradients = {
                    k: float(p.grad.norm())
                    for k, p in net.named_parameters()
                    if k.startswith("qwen.") and p.requires_grad
                }
                if lora and (len(gradients) != 4 or min(gradients.values()) <= 0):
                    raise ValueError("Missing LoRA gradients")
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            curve.append(torch.stack([v.detach() for v in losses]))
        loss = torch.stack(curve).mean(0).tolist()
        which, coeff = predict(net, dev, guard=guard)
        score = audit(
            folder, d, which, coeff, reader, f"轨迹适配  ·  {args.run}  ·  第 {epoch} 轮验证", base
        )
        checkpoint(folder / "model.pt", net, opt, epoch)
        keep, after, reason = decide(score, base, best, settings)
        record = dict(
            round=epoch,
            start_from=selected,
            accepted=keep,
            decision=reason,
            params=settings,
            next_params=after,
            metrics=score,
            train_loss=loss,
            gradients=gradients,
            parity=parity,
        )
        if keep:
            selected = epoch
            best = score["score"]
            stale = 0
            accepted = folder / "model.pt"
        else:
            stale += 1
            restore(accepted, net, opt)
        history.append(record)
        settings = after
        json_file(dest / "rounds.json", history)
        json_file(
            dest / "best.json",
            dict(
                selected=selected,
                score=best,
                path=str(accepted.relative_to(dest)),
                sha256=hashlib.sha256(accepted.read_bytes()).hexdigest(),
            ),
        )
        log(
            epoch,
            reason,
            "score",
            round(score["score"], 6),
            "OCR",
            score["han"]["correct"],
            "changed",
            round(score["switch_rate"], 3),
            {
                key: [round(score[key][k], 6) for k in ("relative", "dtw", "pen_mae", "density")]
                for key in ("han", "math")
            },
        )
        if stale >= 4:
            break
    log("selected", selected, best)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--kind", choices=["motion", "image", "frozen", "joint"], default="joint")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=6362)
    p.add_argument("--steps", type=int, default=170)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--queries", type=int, default=18)
    p.add_argument("--lr", type=float, default=0.0022)
    p.add_argument("--anchor", type=float, default=1.2)
    p.add_argument("--geometry", type=float, default=1.6)
    p.add_argument("--lora", type=float, default=0.055)
    p.add_argument("--guard", action="store_true")
    train(p.parse_args())
