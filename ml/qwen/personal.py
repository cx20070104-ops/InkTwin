"""Per-profile Qwen LoRA updates in memory, using the exported base adapter.

The last blind comparison stays in the browser. There is no filename, character
label, database or checkpoint output in this protocol. The shared MLX model is
used only for the fixed forward pass and never receives per-profile updates.
"""

import copy
import json
import numpy as np
import torch
from safetensors.numpy import load_file
from torch.nn import functional as F

from fetch import REV
from fit import objective, render
from metrics import distances, aggregate
from native import PACKAGE, PREFIX, PROJECTIONS
from network import Teacher, Legacy

AREA = 48 * 48
HEADER = 200  # Version, source family, train/validation counts and 49 float32 values
MAX_SIZE = HEADER + AREA * (16 + 2 * (32 + 12))


def decode_request(raw):
    if len(raw) < HEADER:
        raise ValueError("Missing header")
    version, base, train, val = raw[:4]
    if version != 1 or base >= 4 or not 8 <= train <= 32 or not 4 <= val <= 12:
        raise ValueError("Unexpected personal tuning request")
    if len(raw) != HEADER + AREA * (16 + 2 * (train + val)):
        raise ValueError("Wrong sample count")
    values = np.frombuffer(raw, dtype="<f4", count=49, offset=4).copy()
    if not np.isfinite(values).all() or np.abs(values).max() > 1.00001:
        raise ValueError("Invalid conditioning data")
    tiles = np.frombuffer(raw, dtype="uint8", offset=HEADER).reshape(-1, 48, 48).astype("f") / 255
    if (tiles.sum((1, 2)) < 1).any():
        raise ValueError("Empty tile")
    return tiles[:16], tiles[16:].reshape(-1, 2, 48, 48), train, base, values[1:], float(values[0])


def exported_teacher(dest=PACKAGE):
    config = json.loads((dest / "config.json").read_text())
    if config["revision"] != REV or config["layer"] != 35 or config["alpha"] != 2 * config["rank"]:
        raise ValueError("Incompatible Qwen adapter")
    state = load_file(str(dest / "head.safetensors"))
    lora = load_file(str(dest / "adapter.safetensors"))
    for key, suffix in PROJECTIONS.items():
        for side in ("A", "B"):
            state["qwen." + key + "." + side] = lora[PREFIX + suffix + "." + side].T.copy()
    model = Teacher(rank=config["rank"], local=config["local"])
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in state.items()})
    model.requires_grad_(False)
    model.qwen.requires_grad_(True)
    model.eval()
    return model


@torch.no_grad()
def make_batch(pairs, base, code, weight, device="cpu"):
    query = torch.as_tensor(pairs[:, 0], device=device)[None, :, None]
    code = torch.as_tensor(code, device=device)[None]
    return dict(
        query=query,
        truth=torch.as_tensor(pairs[:, 1], device=device)[:, None],
        prior=Legacy().to(device)(code, query),
        code=code,
        base=torch.eye(4, device=device)[base : base + 1],
        weight=torch.tensor([weight], dtype=torch.float32, device=device),
    )


def compare(model, z, batch):
    return model.decoder(
        z, batch["code"], batch["base"], batch["weight"], batch["query"], batch["prior"]
    )


@torch.no_grad()
def measure(model, z, batch):
    pred = render(batch, *compare(model, z, batch)).cpu().numpy()[:, 0]
    truth = batch["truth"].cpu().numpy()[:, 0]
    result = aggregate(distances(pred, truth))
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("Invalid validation image")
    return result


def tune(model, residual, attention, train, valid, rounds=6, steps=8, lr=0.0006):
    """Always use a request-local instance. Never update the decoder or selection data."""
    if any(p.requires_grad for p in (*model.readout.parameters(), *model.decoder.parameters())):
        raise ValueError("Expected a frozen readout and decoder")

    def embed():
        return model.embed(residual, attention)

    def snapshot():
        return copy.deepcopy((model.qwen.state_dict(), opt.state_dict()))

    opt = torch.optim.AdamW(model.qwen.parameters(), lr=lr, weight_decay=0.0)
    initial = embed().detach()
    baseline = measure(model, initial, valid)
    best, best_cost, selected = snapshot(), 1.0, 0
    history, stale = [], 0
    anchor = 0.012
    settings = dict(density=1.5, ink=2.0, edge=0.65, anchor=0.008)
    for i in range(1, rounds + 1):
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            z = embed()
            flow, pen = compare(model, z, train)
            loss = objective(train, flow, pen, settings) + anchor * F.mse_loss(z, initial)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.qwen.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        candidate = embed().detach()
        metrics = measure(model, candidate, valid)

        def ratio(k):
            a, b = metrics[k], baseline[k]
            if k == "ssim":
                a, b = 1 - a, 1 - b
            return (a + 0.0001) / (b + 0.0001)

        cost = (
            0.50 * ratio("density")
            + 0.25 * ratio("chamfer")
            + 0.20 * ratio("ssim")
            + 0.05 * ratio("ink")
        )
        keep = (
            cost < best_cost - 0.0002
            and metrics["density"] <= baseline["density"]
            and ratio("chamfer") <= 1.015
            and metrics["ssim"] >= baseline["ssim"] - 0.005
        )
        history.append(
            dict(
                round=i,
                score=cost,
                **metrics,
                accepted=keep,
                reason=(
                    None if keep else
                    "density" if metrics["density"] > baseline["density"] else
                    "chamfer" if ratio("chamfer") > 1.015 else
                    "ssim" if metrics["ssim"] < baseline["ssim"] - 0.005 else
                    "no-gain"
                ),
                lr=lr,
                gradient=grad.item(),
                fromRound=selected,
                trainLoss=loss.detach().item(),
            )
        )
        if keep:
            best, best_cost, selected, stale = snapshot(), cost, i, 0
            lr *= 0.85
        else:
            # Optimizer moments are part of the checkpoint. Rejected runs must
            # not leak their momentum into the following round.
            model.qwen.load_state_dict(best[0])
            opt.load_state_dict(copy.deepcopy(best[1]))
            stale += 1
            lr *= 0.45
            anchor *= 1.5
            if stale >= 2:
                break
    return dict(
        vector=embed().detach().cpu().flatten().tolist(),
        initial=initial.cpu().flatten().tolist(),
        history=history,
        selected=selected,
        baseline=baseline,
        steps=steps,
        train=len(train["truth"]),
        validation=len(valid["truth"]),
    )


def personalize(encoder, raw):
    torch.set_num_threads(3)
    support, pairs, size, base, code, weight = decode_request(raw)
    residual, attention, reference = encoder(support)
    model = exported_teacher()
    r, a = (torch.from_numpy(x.astype("f"))[None] for x in (residual, attention))
    with torch.no_grad():
        h = model.qwen(r, a)
        if F.cosine_similarity(h, torch.from_numpy(reference.astype("f"))[None], dim=-1).mean() < 0.999:
            raise ValueError("Full model and local adapter differ")
    train = make_batch(pairs[:size], base, code, weight)
    val = make_batch(pairs[size:], base, code, weight)
    return tune(model, r, a, train, val)
