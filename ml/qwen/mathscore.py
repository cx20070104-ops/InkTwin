"""Common development and locked-evaluation metrics for open symbol fonts."""

import csv, json, hashlib
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from mathdata import HERE, CHARS, SPEC
from mathstroke import pooled, errors


def write(path, x):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(net):
    return dict(
        version=1,
        model=net.model,
        kind=net.kind,
        spec=sha(SPEC),
        fields=sha(HERE / "fields.npz"),
        encoder=getattr(getattr(net, "qwen", None), "revision", None),
    )


def save(path, net, opt, epoch):
    tmp = path.with_suffix(".part")
    torch.save(
        dict(model=net.state_dict(), opt=opt.state_dict(), epoch=epoch, signature=signature(net)), tmp
    )
    tmp.replace(path)


def restore(path, net, opt=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["signature"] != signature(net):
        raise ValueError("Incompatible model or reference curves")
    net.load_state_dict(ckpt["model"])
    if opt is not None:
        opt.load_state_dict(ckpt["opt"])
    return ckpt["epoch"]


def projection(x):
    y = pooled(x)
    return F.normalize(y - y.mean(-1, keepdim=True), dim=-1)


class Reader:
    """A simple, reproducible nearest-neighbour check without using held-out typefaces."""

    def __init__(self, train):
        if train.part != "train":
            raise ValueError("Reader must use only training examples")
        self.gallery = projection(
            train.images[: train.n].flatten(0, 1).unsqueeze(1).float() / 255.0
        ).T.contiguous()

    def __call__(self, x):
        return (projection(x) @ self.gallery).argmax(1) % len(CHARS)


def grid(out, d, source, images, truth):
    ncol = 12
    canvas = Image.new("RGB", (134 + 54 * ncol, 4 * 245 + 6), "#f4f4ef")
    pen = ImageDraw.Draw(canvas)
    for block in range(4):
        y = 245 * block + 8
        pen.text((9, y), d.names[block], fill="#194539")
        support = d.support_images.reshape(-1, 16, 1, 48, 48)[block]
        for r, (label, im) in enumerate(
            zip(
                ["16 refs (first 12)", "Fixed", "Predicted", "Target"],
                [support, source[block], images[block], truth[block]],
            )
        ):
            pen.text((9, y + 35 + r * 53), label, fill="#133f41" if r == 2 else "#424956")
            for col, a in enumerate(im[:ncol, 0]):
                arr = np.rint((1 - a.cpu().numpy()) * 255).astype("uint8")
                canvas.paste(Image.fromarray(arr), (126 + 54 * col, y + 17 + r * 53))
    canvas.save(out / "comparison.png")


@torch.no_grad()
def assess(d, alpha, truth, reader, out=None, base=None, params=None):
    q = d.query.flatten()
    n, m = d.query.shape
    metrics = errors(alpha, truth)
    pred = reader(alpha)
    touched = (
        torch.cat([alpha[:, :, 0, :], alpha[:, :, -1, :], alpha[:, :, :, 0], alpha[:, :, :, -1]], -1)
        .flatten(1)
        .amax(-1)
        > 0.3
    )
    metrics["correct"] = (pred == q).float()
    metrics["touch"] = touched.float()
    result = {k: v.mean().item() for k, v in metrics.items()}
    result.update(count=len(q), hits=int(metrics["correct"].sum()), touches=int(touched.sum()))
    result["groups"] = {
        k: metrics["score"][mask].mean().item()
        for k, mask in [("digits", q < 10), ("lower", (q >= 10) & (q < 36)), ("upper", q >= 36)]
    }
    per_face = metrics["score"].view(-1, d.n, m).mean((0, 2)).tolist()
    result["faces"] = dict(zip(d.names, per_face))
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
        write(out / "metrics.json", result)
        arrays = {k: v.cpu().numpy() for k, v in metrics.items()}
        with (out / "glyphs.csv").open("w", encoding="utf8", newline="") as f:
            csvout = csv.writer(f)
            csvout.writerow(["font", "group", "char", "read", *arrays])
            for k, (c, p) in enumerate(zip(q.tolist(), pred.tolist())):
                csvout.writerow(
                    [
                        d.names[k // m % d.n],
                        k // m // d.n,
                        CHARS[c],
                        CHARS[p],
                        *[float(a[k]) for a in arrays.values()],
                    ]
                )
        if params is not None:
            np.savez_compressed(
                out / "predictions.npz",
                params=params.cpu().numpy(),
                alpha=(alpha * 255).round().byte().cpu().numpy(),
                **arrays,
            )
        if base is not None:
            grid(out, d, *[im.reshape(n, m, 1, 48, 48) for im in [base, alpha, truth]])
    return result


def shuffle(d):
    n = len(d.images)
    order = torch.arange(n, device=d.device).view(-1, d.n).roll(1, 1).flatten()
    if not (
        torch.equal(d.support[order], d.support)
        and torch.equal(d.query[order], d.query)
        and (d.face[order] != d.face).all()
    ):
        raise ValueError("Style control must keep the same letters and change fonts")
    return order


@torch.no_grad()
def predict(net, d, engine, mode="full", all_symbols=False):
    net.eval()
    ids = shuffle(d) if mode == "shuffle" else torch.arange(len(d.images), device=d.device)
    q = torch.arange(len(CHARS), device=d.device).expand(len(ids), -1) if all_symbols else d.query
    chunk = 48
    delta = torch.cat(
        [
            net(d, ids[i : i + chunk], q[i : i + chunk], "off" if mode == "off" else "full")
            for i in range(0, len(ids), chunk)
        ]
    )
    return engine.parameters_for(delta)


@torch.no_grad()
def legacy(d, engine):
    """Vectorized reproduction of the website's four-parameter coordinate search."""
    n = len(d.images)
    idx = torch.arange(n, device=d.device)

    def evaluate(ids, p):
        result = errors(engine(ids, p[:, None].expand(-1, ids.size(1), -1)), d.target(idx, ids))
        return {k: v.view(n, -1).mean(1) for k, v in result.items()}

    p = engine.base.expand(n, -1).clone()
    base = evaluate(d.valid, p)
    best = base["score"]
    scale = torch.ones(n, device=d.device)
    stale = torch.zeros_like(scale)
    for _ in range(6):
        trial = p.clone()
        cost = evaluate(d.support, trial)["score"]
        for i, (step, low, high) in enumerate(
            [(0.013, 0.028, 0.107), (0.085, -0.19, 0.32), (0.076, 0.8, 1.16), (0.044, -0.115, 0.115)]
        ):
            origin = trial.clone()
            for sign in (-1, 1):
                v = origin.clone()
                v[:, i] = (v[:, i] + sign * scale * step).clamp(low, high)
                error = evaluate(d.support, v)["score"]
                ok = error < cost - 0.00001
                trial = torch.where(ok[:, None], v, trial)
                cost = torch.where(ok, error, cost)
        val = evaluate(d.valid, trial)
        ok = (
            (val["score"] < best - 0.0001)
            & (val["density"] <= base["density"] + 0.001)
            & (val["shape"] <= base["shape"] + 0.003)
            & (stale < 2)
        )
        best = torch.where(ok, val["score"], best)
        p = torch.where(ok[:, None], trial, p)
        scale *= torch.where(ok, 0.76, 0.5)
        stale = torch.where(ok, 0.0, stale + 1)
    return p[:, None].expand(-1, len(CHARS), -1)


def subset(values, ids):
    return values[torch.arange(len(ids), device=ids.device)[:, None], ids]


@torch.no_grad()
def personalize(d, engine, original, learned):
    """Choose only by the eight calibration characters. Keep queries hidden."""
    truth = d.target(torch.arange(len(d.images), device=d.device), d.valid)

    def evaluate(p):
        metric = errors(engine(d.valid, subset(p, d.valid)), truth)
        return {k: v.reshape(d.valid.shape).mean(1) for k, v in metric.items()}

    a, b = evaluate(original), evaluate(learned)
    use = (
        (b["score"] < a["score"] - 0.0001)
        & (b["density"] <= a["density"] + 0.001)
        & (b["shape"] <= a["shape"] + 0.003)
    )
    return torch.where(use[:, None, None], learned, original), use
