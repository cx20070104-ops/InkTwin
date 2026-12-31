"""Train a bounded symbol renderer and save auditable development decisions."""

import argparse, json, time, math, re
import numpy as np
import torch
from mathdata import CHARS, HERE
from mathnet import Examples, SymbolNet, objective, REVISIONS
from mathstroke import Pen
from mathscore import Reader, predict, assess, save, restore, sha, write

RUNS = HERE / "symbol-runs"


def choose(score, base, best, settings):
    after = settings.copy()
    if score["correct"] < base["correct"] - 0.01 or score["touch"] > base["touch"] + 0.01:
        after["anchor"] *= 1.65
        reason = "identity or boundary"
    elif score["density"] > base["density"] + 0.001 or score["shape"] > base["shape"] + 0.003:
        after["mass"] *= 0.7
        after["anchor"] *= 1.25
        reason = "ink or shape"
    elif any(v > base["groups"][k] * 1.01 for k, v in score["groups"].items()):
        after["anchor"] *= 1.35
        reason = "one symbol group regressed"
    elif score["score"] >= best - 0.00001:
        reason = "no gain"
    else:
        after["lr"] *= 0.92
        return True, after, "keep"
    after["lr"] *= 0.63
    return False, after, "restore: " + reason


def load_run(run, device, factory=SymbolNet):
    folder = RUNS / run
    info = json.loads((folder / "args.json").read_text())
    best = json.loads((folder / "best.json").read_text())
    path = folder / best["path"]
    if sha(path) != best["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    net = factory(info["kind"], info["model"]).to(device)
    if restore(path, net) != best["selected"]:
        raise ValueError("Wrong checkpoint")
    return net.eval(), info, best


@torch.no_grad()
def guidance(mentor, device, engine):
    net, info, best = load_run(mentor, device)
    if best["selected"] == 0 or net.kind == "student":
        raise ValueError("Expected an accepted Qwen teacher")
    train = Examples("train", device, info["model"]).summaries(engine)
    out = []
    for ids in torch.arange(len(train.images), device=device).split(24):
        q = torch.arange(len(CHARS), device=device).expand(len(ids), -1)
        out.append(net(train, ids, q))
    return torch.cat(out)


def train(args, *, factory=SymbolNet, examples=None, deadline=None, on_round=None):
    start = time.monotonic()

    def log(*a):
        print(round(time.monotonic() - start, 2), *a, flush=True)

    if not re.fullmatch("[a-z0-9][a-z0-9-]{0,70}", args.run):
        raise ValueError("Bad run name")
    if args.teacher and args.kind != "student":
        raise ValueError("Teacher is only used by student models")
    if not (
        1 <= args.rounds <= 50
        and 5 <= args.steps <= 2000
        and 2 <= args.batch <= 60
        and 1 <= args.queries <= 38
    ):
        raise ValueError("Invalid step or batch settings")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dest = RUNS / args.run
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "args.json", vars(args))
    model = None if args.kind == "student" else args.model
    engine = Pen(args.device)
    net = factory(args.kind, args.model).to(args.device)
    teacher = guidance(args.teacher, args.device, engine) if args.teacher else None
    if examples is None:
        data = Examples("train", args.device, model).summaries(engine)
        dev = Examples("dev", args.device, model).summaries(engine)
    else:
        data, dev = examples
        if (data.part, dev.part) != ("train", "dev"):
            raise ValueError("Unexpected training split")
    reader = Reader(data)
    parity = net.calibrate(data)
    head = [p for k, p in net.named_parameters() if not k.startswith("qwen.") and p.requires_grad]
    lora = {k: p for k, p in net.named_parameters() if k.startswith("qwen.") and p.requires_grad}
    log(
        "params",
        sum(p.numel() for p in head),
        "LoRA",
        sum(p.numel() for p in lora.values()),
        "replay",
        parity,
    )
    groups = [{"params": head, "factor": 1.0}]
    if lora:
        groups.append({"params": list(lora.values()), "factor": args.lora})
    opt = torch.optim.AdamW(groups, weight_decay=0.004, lr=args.lr)
    truth = dev.target(torch.arange(len(dev.images), device=dev.device), dev.query)
    base_p = engine.base.expand(*dev.query.shape, 7)
    initial = engine(dev.query, base_p)
    base = assess(dev, initial, truth, reader, dest / "base", initial, base_p)
    settings = dict(
        lr=args.lr, anchor=args.anchor, mass=args.mass, contrast=args.contrast, mentor=args.mentor
    )
    accepted = dest / "initial.pt"
    save(accepted, net, opt, 0)
    history = []
    best = base["score"]
    selected = stale = 0
    log("base", best, base["hits"], base["touches"], base["groups"])
    for epoch in range(1, args.rounds + 1):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Training deadline")
        net.train()
        curve = []
        grad = {}
        for i in range(args.steps):
            if i % 10 == 0 and deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Training deadline")
            for group in opt.param_groups:
                group["lr"] = (
                    settings["lr"] * group["factor"] * min(1, ((epoch - 1) * args.steps + i + 1) / 16.0)
                )
            opt.zero_grad(set_to_none=True)
            ids, q, target = data.draw(rng, args.batch, args.queries)
            losses = objective(data, net, engine, ids, q, target, settings, teacher)
            losses[0].backward()
            if i == args.steps - 1 and lora:
                grad = {k: p.grad.norm().item() for k, p in lora.items()}
                if len(grad) != getattr(net.qwen, "expected_gradients", 4) or not all(
                    math.isfinite(v) and v > 0 for v in grad.values()
                ):
                    raise ValueError("Missing LoRA gradient")
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            curve.append(torch.stack([x.detach() for x in losses]))
        folder = dest / f"round-{epoch:02}"
        params = predict(net, dev, engine)
        result = assess(dev, engine(dev.query, params), truth, reader, folder, initial, params)
        for mode in ["shuffle", "off"] if lora else ["shuffle"]:
            check = predict(net, dev, engine, mode)
            result[mode] = assess(dev, engine(dev.query, check), truth, reader)["score"]
        keep, after, reason = choose(result, base, best, settings)
        save(folder / "model.pt", net, opt, epoch)
        history.append(
            dict(
                round=epoch,
                start_from=selected,
                params=settings,
                next_params=after,
                accepted=keep,
                decision=reason,
                gradients=grad,
                parity=parity,
                train_loss=torch.stack(curve).mean(0).tolist(),
                metrics=result,
            )
        )
        if keep:
            accepted = folder / "model.pt"
            best = result["score"]
            stale = 0
            selected = epoch
        else:
            if restore(accepted, net, opt) != selected:
                raise ValueError("Incomplete rollback")
            stale += 1
        settings = after
        write(dest / "rounds.json", history)
        write(
            dest / "best.json",
            dict(
                selected=selected, score=best, path=str(accepted.relative_to(dest)), sha256=sha(accepted)
            ),
        )
        log(
            epoch,
            reason,
            round(result["score"], 6),
            "KNN",
            result["hits"],
            "edge",
            result["touches"],
            "mismatch",
            round(result["shuffle"], 6),
            "off",
            round(result.get("off", 0), 6),
        )
        if on_round is not None and not on_round(dest, history, base):
            break
        if stale >= 4:
            break
    net, _, best = load_run(args.run, args.device, factory)
    score = assess(dev, engine(dev.query, predict(net, dev, engine)), truth, reader)["score"]
    if abs(score - best["score"]) > 1e-5:
        raise ValueError("Replay mismatch")
    log("selected", selected, "reloaded", score)
    return best


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    p.add_argument("--kind", choices=["joint", "frozen", "student", "vision"], default="joint")
    p.add_argument("--model", choices=list(REVISIONS), default="4b")
    p.add_argument("--seed", type=int, default=6362)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--steps", type=int, default=140)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--queries", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--lora", type=float, default=0.04)
    p.add_argument("--mass", type=float, default=0.065)
    p.add_argument("--contrast", type=float, default=0.0)
    p.add_argument("--anchor", type=float, default=0.012)
    p.add_argument("--mentor", type=float, default=0.07)
    p.add_argument("--teacher", default="")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
