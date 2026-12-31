"""Round-based adaptation. Only development metrics may affect training decisions."""

import argparse
import json
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from episodes import Episodes
from fetch import WORK, REV
from metrics import Evaluator, grid, summarize, save_csv
from network import Teacher, warp
from continuity import continuity_loss, ink_metrics, check_continuity, centerline_loss


def render(batch, flow=None, pen=None):
    if flow is None:
        flow = batch["prior"].reshape(-1, 2, 6, 6)
        pen = batch["weight"].repeat_interleave(batch["query"].shape[1])
    return warp(batch["query"].flatten(0, 1), flow, pen)


def objective(batch, flow, pen, params):
    image = render(batch, flow, pen)
    y = batch["truth"]

    def shape(n):
        a = F.avg_pool2d(image, n).flatten(1)
        b = F.avg_pool2d(y, n).flatten(1)
        return 1 - F.cosine_similarity(a - a.mean(1, True), b - b.mean(1, True)).mean()

    density = F.l1_loss(F.avg_pool2d(image, 4), F.avg_pool2d(y, 4))
    ink = (image - y).mean((1, 2, 3)).abs().mean()
    # Prevent desaturated gray edges from looking like better stroke alignment.
    edge = (image - F.avg_pool2d(image, 3, 1, 1)).abs().mean((1, 2, 3))
    edge_true = (y - F.avg_pool2d(y, 3, 1, 1)).abs().mean((1, 2, 3))
    smooth = (flow[:, :, 1:] - flow[:, :, :-1]).square().mean() + (
        flow[:, :, :, 1:] - flow[:, :, :, :-1]
    ).square().mean()
    deviation = (flow - batch["prior"].reshape_as(flow)).square().mean()
    extra = params.get('continuity', 0)
    skeleton = params.get('skeleton', 0)
    return (
        shape(4)
        + 0.55 * shape(2)
        + 0.3 * shape(6)
        + params["density"] * density
        + params["ink"] * ink
        + params["edge"] * F.l1_loss(edge, edge_true)
        + 0.01 * smooth
        + params["anchor"] * deviation
        + (extra * continuity_loss(image, y) if extra else 0)
        + (skeleton * centerline_loss(image, y) if skeleton else 0)
    )


def score(s, base):
    # A fixed loss relative to Transfer v1. Lower is better. OCR is a guardrail.
    def ratio(k):
        if k in ("ssim", "dino"):
            return (1 - s[k]) / max(1e-6, 1 - base[k])
        return s[k] / max(1e-6, base[k])

    raw = sum(
        w * ratio(k)
        for k, w in [("density", 0.32), ("ink", 0.12), ("chamfer", 0.24), ("ssim", 0.18), ("dino", 0.14)]
    )
    return raw + 1.25 * max(0, base["ocr"] - s["ocr"])


def contrast(z):
    # Symmetric cross-entropy. Each positive pair shows different characters
    # from the same face, with the same geometric and ink perturbations.
    a, b = F.normalize(z, dim=1).chunk(2, dim=0)
    sim = (a @ b.T) / 0.18
    target = torch.arange(len(a), device=z.device)
    return 0.5 * (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target))


def decide(current, baseline, best, params):
    settings = params.copy()
    a, b = current["total"], baseline["total"]
    loss = score(a, b)
    worst = max(current["faces"][k]["density"] / v["density"] for k, v in baseline["faces"].items())
    reject = a["ocr"] < b["ocr"] - 0.01 or worst > 1.035 or a["chamfer"] > b["chamfer"] * 1.03
    keep = not reject and loss < best - 1e-5
    if reject:
        settings["anchor"] = min(0.08, params["anchor"] * 1.8)
        settings["edge"] = min(2.0, params["edge"] * 1.25)
        settings["lr"] *= 0.6
        reason = "可读性、单款密度或笔画距离超限，回退并加强形变约束"
    elif not keep:
        settings["lr"] *= 0.65
        settings["anchor"] = min(0.08, params["anchor"] * 1.15)
        reason = "综合误差未刷新，回退并下调学习率"
    elif a["ink"] / b["ink"] > a["density"] / b["density"]:
        settings["ink"] = min(6.0, params["ink"] * 1.2)
        reason = "保留，下一轮提高墨量损失权重"
    elif a["dino"] < b["dino"] or a["ssim"] < b["ssim"]:
        settings["edge"] = min(2.0, params["edge"] * 1.2)
        reason = "保留，下一轮加强边缘细节"
    else:
        settings["density"] = min(4.0, params["density"] * 1.10)
        settings["lr"] *= 0.93
        reason = "保留，下一轮细化局部结构"
    return loss, keep, settings, reason


def readable_decision(current, baseline, parent, best, settings):
    """Never select fewer correct dev glyphs than the starting model.

    The auxiliary classifier is not involved in validation. Changing its
    weight only affects the next training round, never the test scores.
    """
    cost, keep, update, reason = decide(current, baseline, best, settings)
    a, b = current["total"], parent["total"]
    lost = a["ocr"] < b["ocr"] - 1e-9
    drift = (
        a["density"] > b["density"] * 1.002
        or a["chamfer"] > b["chamfer"] * 1.01
        or a["ssim"] < b["ssim"] - .001
        or any(current["faces"][k]["density"] > v["density"] * 1.018
               for k, v in parent["faces"].items())
    )
    if lost or drift:
        update = settings.copy()
        update["lr"] *= .62
        if lost:
            update["content"] = min(.18, settings["content"] * 1.4)
            reason = "识字数低于起点，回退并提高内容损失权重"
        else:
            update["content"] = max(.001, settings["content"] * .65)
            update["edge"] = min(2., settings["edge"] * 1.15)
            reason = "笔形偏离起点，回退并降低内容损失权重"
        keep = False
    return cost, keep, update, reason


def json_file(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))


def checkpoint(path, model, opt, epoch):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, revision=REV), path)


def restore(path, model, opt=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["revision"] == REV
    model.load_state_dict(saved["model"])
    if opt is not None:
        opt.load_state_dict(saved["opt"])
    return saved["epoch"]


def report(path, history):
    lines = [
        "# 每轮验证记录",
        "",
        "固定验证集，分数越小越好。OCR 为整字识别率。",
        "",
        "|轮次|相对误差|分区误差|墨量误差|笔画距离|SSIM|DINO|OCR|决策|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in history:
        row = item["metrics"]["total"]
        numbers = [item["score"]] + [
            row[k] for k in ["density", "ink", "chamfer", "ssim", "dino", "ocr"]
        ]
        lines.append(
            "|"
            + str(item["round"])
            + "|"
            + "|".join(f"{n:.5f}" for n in numbers)
            + "|"
            + item["decision"]
            + "|"
        )
    (path / "rounds.md").write_text(chr(10).join(lines) + chr(10))
    json_file(path / "rounds.json", history)


def train(args):
    if args.skeleton < 0 or (args.skeleton and args.continuity is None):
        raise ValueError('Skeleton training requires continuity checks and a nonnegative weight')
    if args.continuity is not None and (not args.resume_teacher or not args.reader or args.continuity < 0):
        raise ValueError('Continuity trials need a parent, reader and nonnegative weight')
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dest = WORK / "runs" / args.run
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    def log(*a):
        print(f"{time.monotonic() - start:.1f}s", *a, flush=True)

    trainset = Episodes("train", args.device, paired=args.paired)
    dev = Episodes("dev", args.device)
    batch = dev.fixed()
    if args.adapter_only and (not args.resume_teacher or args.distill or args.frozen):
        raise ValueError("Use --adapter-only with a trained teacher and trainable LoRA")
    reader = None
    if args.reader:
        from content import load
        reader = load(args.reader, trainset.chars, args.device)
    if args.distill or args.resume_teacher:
        from evaluate import load_teacher

        if args.distill and args.resume_teacher:
            raise ValueError("Choose distillation or continuation")
        model = load_teacher(args.distill or args.resume_teacher, args.device)
        args.local = model.decoder.adjust is not None
    else:
        model = Teacher(calibrated=not args.uncalibrated, local=args.local).to(args.device)
        model.calibrate(trainset.shared["reference"])
    json_file(dest / "args.json", vars(args))
    if args.frozen:
        model.qwen.requires_grad_(False)
    if args.adapter_only:
        # Avoid a newly fitted decoder masking the effect of the Qwen update.
        model.readout.requires_grad_(False)
        model.decoder.requires_grad_(False)
        with torch.no_grad():
            trainset.shared["initial_style"] = torch.cat([
                model.embed(residual, attention)
                for residual, attention in zip(
                    trainset.shared["residual"].split(16),
                    trainset.shared["attention"].split(16),
                )
            ]).detach()
    with torch.no_grad():
        h = model.qwen(batch["residual"], batch["attention"], False)
        cosine = F.cosine_similarity(h, batch["reference"], dim=-1).mean().item()
        if cosine < 0.999:
            raise ValueError("Qwen tail parity error")
    if args.distill:
        from distill import from_teacher

        model = from_teacher(model, trainset, dev)
        batch = dev.fixed()
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "scale": 1.0}]
    else:
        groups = [
            {"params": list(model.qwen.parameters()), "scale": args.lora_scale},
            {"params": list(model.readout.parameters()), "scale": 0.6},
            {"params": list(model.decoder.parameters()), "scale": 1.0},
        ]
    if args.adapter_only:
        groups = groups[:1]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    settings = dict(lr=args.lr, density=1.5, ink=2.0, edge=0.65, anchor=0.008)
    if reader is not None:
        settings["content"] = args.content
    if args.continuity is not None:
        settings['continuity'] = args.continuity
        settings['skeleton'] = args.skeleton
    checkpoint(dest / "initial.pt", model, opt, 0)
    path = dest / "initial.pt"
    best = 1.0
    history, stale = [], 0
    x = batch["query"].flatten(0, 1).cpu().numpy()
    y = batch["truth"].cpu().numpy()
    legacy = render(batch).cpu().numpy()
    evaluator = Evaluator(dev.labels, y)
    def measure(image):
        values, recognized = evaluator.evaluate(image)
        if args.continuity is not None:
            values.update(ink_metrics(image, y))
        return values, recognized
    baseline = {}
    for name, im in [("base", x), ("transfer", legacy)]:
        values, ocr = measure(im)
        baseline[name] = summarize(values, dev.names)
        save_csv(dest / (name + ".csv"), evaluator.labels, dev.names, values, ocr)
    if args.resume_teacher:
        with torch.no_grad():
            start_pred = render(batch, *model(batch)[:2]).cpu().numpy()
        values, ocr = measure(start_pred)
        baseline["parent"] = summarize(values, dev.names)
        save_csv(dest / "parent.csv", evaluator.labels, dev.names, values, ocr)
        np.save(dest / "parent.npy", start_pred)
        best = score(baseline["parent"]["total"], baseline["transfer"]["total"])
        log("parent", args.resume_teacher, "score", best, baseline["parent"]["total"])
    json_file(dest / "baseline.json", baseline)
    log("Qwen parity", cosine, "samples", len(trainset), "baseline", baseline["transfer"]["total"])
    for epoch in range(1, args.rounds + 1):
        out = dest / f"round-{epoch:02}"
        out.mkdir()
        model.train()
        for group in opt.param_groups:
            group["lr"] = settings["lr"] * group["scale"]
        losses, grad_records, content_losses = [], [], []
        for step in range(args.steps):
            t = trainset.draw(rng, args.batch, args.queries)
            opt.zero_grad(set_to_none=True)
            flow, pen, z = model(t)
            loss = objective(t, flow, pen, settings)
            if args.adapter_only:
                loss = loss + args.style_anchor * F.mse_loss(z, t["initial_style"])
            if reader is not None:
                logits = reader(render(t, flow, pen))
                ce = F.cross_entropy(logits, t["char_index"])
                content_losses.append(ce.detach())
                loss = loss + settings["content"] * ce
            if args.distill:
                loss = loss + model.distillation_loss(t, flow, z)
            elif args.paired:
                loss = loss + args.contrast * contrast(z)
            loss.backward()
            if not args.distill and step in (2, args.steps - 1):
                grad_records.append(
                    {
                        k: float(p.grad.norm().item())
                        for k, p in model.qwen.named_parameters()
                        if p.grad is not None
                    }
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if step in (0, 24) or (step + 1) % 100 == 0:
                log("round", epoch, "step", step + 1, "loss", round(loss.item(), 6))
        if not (args.distill or args.frozen) and (
            len(grad_records[-1]) != 4 or not all(n > 0 for n in grad_records[-1].values())
        ):
            raise ValueError("Missing LoRA gradient")
        model.eval()
        with torch.no_grad():
            flow, pen, z = model(batch)
            pred = render(batch, flow, pen).cpu().numpy()
            if args.distill:
                agreement = float(F.cosine_similarity(z, batch["teacher_style"]).mean().item())
            else:
                off = render(batch, *model(batch, "frozen")[:2]).cpu().numpy()
        values, ocr = measure(pred)
        metrics = summarize(values, dev.names)
        if args.resume_teacher and reader is not None:
            cost, keep, updated, reason = readable_decision(
                metrics, baseline["transfer"], baseline["parent"], best, settings
            )
        else:
            cost, keep, updated, reason = decide(metrics, baseline["transfer"], best, settings)
        if args.continuity is not None:
            keep, updated, reason = check_continuity(
                metrics, baseline['parent'], keep, settings, updated, reason
            )
        record = dict(
            round=epoch,
            start_from=path.parent.name if path.name != "initial.pt" else "initial",
            loss=float(torch.stack(losses).mean().item()),
            score=cost,
            accepted=keep,
            decision=reason,
            params=settings,
            next_params=updated,
            metrics=metrics,
            parity_cosine=cosine,
        )
        if content_losses:
            record["reader_loss"] = float(torch.stack(content_losses).mean())
        if args.distill:
            record["student_teacher_cosine"] = agreement
        else:
            record.update(
                lora_gradient_norms=grad_records,
                lora_pixel_change=float(np.abs(pred - off).mean()),
                lora_parameter_norms={
                    k: p.detach().norm().item() for k, p in model.qwen.named_parameters()
                },
            )
        checkpoint(out / "model.pt", model, opt, epoch)
        json_file(out / "metrics.json", record)
        np.save(out / "generated.npy", pred)
        save_csv(out / "glyphs.csv", evaluator.labels, dev.names, values, ocr)
        kind = "浏览器蒸馏" if args.distill else ("冻结对照" if args.frozen else "Qwen3-VL")
        grid(
            out / "comparison.png",
            dev,
            [("基础字", x), ("Transfer", legacy), ("本轮生成", pred), ("目标字", y)],
            f"InkTwin    {kind}  ·  第 {epoch} 轮验证",
        )
        history.append(record)
        report(dest, history)
        log(
            "round",
            epoch,
            "score",
            round(cost, 6),
            reason,
            metrics["total"],
            "style cosine" if args.distill else "LoRA pixel change",
            agreement if args.distill else record["lora_pixel_change"],
        )
        if keep:
            best, path, stale = cost, out / "model.pt", 0
        else:
            stale += 1
            restore(path, model, opt)
        settings = updated
        json_file(dest / "best.json", {"path": str(path.relative_to(dest)), "score": best})
        if stale >= args.patience:
            log("early stop", stale)
            break
    log("selected", path, "score", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1674)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--queries", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.0012)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--uncalibrated", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--distill", metavar="TEACHER")
    parser.add_argument("--contrast", type=float, default=0.035)
    parser.add_argument("--lora-scale", type=float, default=0.34)
    parser.add_argument("--reader", help="Frozen training-only classifier from content.py")
    parser.add_argument("--content", type=float, default=.04)
    parser.add_argument("--resume-teacher", help="Continue from a selected Qwen checkpoint")
    parser.add_argument("--adapter-only", action="store_true")
    parser.add_argument("--style-anchor", type=float, default=.018)
    parser.add_argument('--continuity', type=float, help='Directional ink loss. Zero is the matched control.')
    parser.add_argument('--skeleton', type=float, default=0., help='Symmetric soft centerline coverage weight.')
    train(parser.parse_args())
