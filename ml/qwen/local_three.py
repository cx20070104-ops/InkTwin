"""Full-width 4-bit 8B rehearsal using the same three-block Replay as the BF16 trial.

Run local_prefix.py first in the MLX environment. Use Transformers 4.57.3 here.
The matched frozen branch can cache frozen outputs after a full replay check.
"""

import json
import argparse
import time
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from mathdata import HERE, PROMPT
from math8mlx import WEIGHTS, REV
from local_prefix import PREFIX
from mathnet import Examples, SymbolNet
from mathfit import train, parser, RUNS
from mathstroke import Pen
from mathscore import write, sha
from cloud_tail import Replay


def blocks(device, dt):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextConfig,
        Qwen3VLTextDecoderLayer,
        Qwen3VLTextRMSNorm,
        Qwen3VLTextRotaryEmbedding,
    )

    cfg = Qwen3VLTextConfig(**json.loads((WEIGHTS / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    layers = []
    for i in (33, 34, 35):
        with torch.device("meta"):
            mod = Qwen3VLTextDecoderLayer(cfg, i)
        with np.load(PREFIX / f"layer-{i}.npz") as data:
            assert data["revision"].item() == REV
            weights = {
                name: torch.from_numpy(data[name]).to(device=device, dtype=dt)
                for name in mod.state_dict()
            }
            mod.load_state_dict(weights, strict=True, assign=True)
        layers.append(mod.eval().requires_grad_(False))
        print("loaded", i, flush=True)
    with np.load(PREFIX / "final.npz") as f:
        assert f["revision"].item() == REV
        norm = Qwen3VLTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        norm.load_state_dict({"weight": torch.from_numpy(f["norm"])})
        norm = norm.eval().to(device=device, dtype=dt).requires_grad_(False)
        indices = torch.as_tensor(f["indices"], dtype=torch.long, device=device)
    with np.load(PREFIX / "dev/0000.npz") as f:
        position = torch.as_tensor(f["position"], dtype=torch.long)
        dummy = torch.tensor([0.0], dtype=dt)
        phases = tuple(v.to(device) for v in Qwen3VLTextRotaryEmbedding(cfg)(dummy, position))
    return (layers, norm, phases, indices), position.numpy()


def make(spec, device, kind):
    class LocalTail(Replay):
        use_cached = False

        def forward(self, prefix, placeholder, enabled=True):
            if self.use_cached:
                return placeholder.float()
            return super().forward(prefix, placeholder, enabled)

    tail = LocalTail(*spec)
    tail.revision = REV + "/dequantized-local-replay-33-35-r8"
    net = SymbolNet(kind, "8b4", tail).to(device)
    return net


def examples(part, device, dt, position, engine):
    if part not in ("train", "dev"):
        raise ValueError(part)
    d = Examples(part, device).summaries(engine)
    support = d.support_sha()
    with np.load(HERE / f"8b4-{part}.npz") as f:
        if f["support_sha"].item() != support or f["revision"].item() != REV:
            raise ValueError(part)
        d.reference = torch.from_numpy(f["reference"]).float().to(device)
    x = (d.support_images * 255).round().byte().reshape(-1, 16, 48, 48).cpu().numpy()
    d.residual = torch.empty((len(d.images), position.shape[-1], 4096), dtype=dt, device=device)
    d.attention = torch.zeros((len(x), 1), device=device)
    for i, img in enumerate(x):
        path = PREFIX / part / f"{i:04}.npz"
        key = hashlib.sha256((REV + PROMPT).encode() + img.tobytes()).hexdigest()
        with np.load(path) as data:
            if (
                data["key"].item() != key
                or not np.array_equal(position, data["position"])
                or data["support_sha"].item() != support
                or data["revision"].item() != REV
            ):
                raise ValueError("Prefix key or phase mismatch")
            d.residual[i] = torch.from_numpy(data["prefix"]).to(device=device, dtype=dt)
    print("loaded", part, len(x), flush=True)
    return d


@torch.no_grad()
def verify(d, net):
    result = []
    for rows in torch.arange(len(d.images), device=d.device).split(12):
        result.append(net.qwen(d.residual[rows], d.attention[rows], False))
    value = torch.cat(result)
    sim = F.cosine_similarity(value, d.reference, dim=-1).mean(-1)
    record = dict(
        mean=float(sim.mean()), minimum=float(sim.min()), groups=len(sim), support_sha=d.support_sha()
    )
    print(d.part, record, flush=True)
    if not torch.isfinite(sim).all() or float(sim.min()) < 0.999:
        raise ValueError("3-layer replay did not match MLX")
    d.attention = value
    # Both matched branches see the same normalization derived from replayed samples.
    d.reference = value
    return record


def exercise(net, d):
    opt = torch.optim.AdamW([p for p in net.qwen.parameters() if p.requires_grad], lr=3e-5)
    count = sum(p.numel() for p in net.qwen.parameters())
    head = sum(p.numel() for n, p in net.named_parameters() if not n.startswith("qwen."))
    if (count, head) != (909312, 163703):
        raise ValueError((count, head))
    start = time.monotonic()
    # Use an artificial target for this local gradient check. Discard the adapters after this.
    y = torch.randn_like(d.reference[:6])
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        output = net.qwen(d.residual[:6], None)
        loss = F.mse_loss(output, y)
        loss.backward()
        norms = [p.grad.norm().item() for p in net.qwen.parameters()]
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    if not all(np.isfinite(norms)) or min(norms) <= 0 or len(norms) != 24:
        raise ValueError(norms)
    with torch.no_grad():
        b = net.qwen(d.residual[:6], None, False)
        a = net.qwen(d.residual[:6], None, True)
        if torch.equal(a, b) or not torch.isfinite(a).all():
            raise ValueError("No adapter effect")
    status = dict(
        lora=count,
        head=head,
        gradient_tensors=len(norms),
        min_norm=min(norms),
        seconds=round(time.monotonic() - start, 2),
        groups_per_step=6,
        check_steps=3,
    )
    print(status, flush=True)
    return status


def run(device, dt, trial, seed):
    torch.set_num_threads(4)
    torch.manual_seed(2703)
    engine = Pen(device)
    spec, position = blocks(device, dt)
    dev = examples("dev", device, dt, position, engine)
    net = make(spec, device, "joint")
    check = dict(
        revision=REV,
        device=device,
        dtype=str(dt),
        validation=verify(dev, net),
        exercise=exercise(net, dev),
    )
    write(PREFIX / "rehearsal.json", check)
    del net
    if not trial:
        return
    data = examples("train", device, dt, position, engine)
    check["train"] = verify(data, make(spec, device, "joint"))
    write(PREFIX / "rehearsal.json", check)

    def factory(kind, model):
        if model != "8b4":
            raise ValueError(model)
        net = make(spec, device, kind)
        net.qwen.use_cached = kind == "frozen"
        return net

    def early_stop(folder, history, base):
        return len(history) != 3 or any(
            r["accepted"] and r["metrics"]["score"] < min(0.18508445, r["metrics"]["shuffle"] - 0.001)
            for r in history
        )

    for kind in ("frozen", "joint"):
        name = f"q4three-{kind}-{seed}"
        args = parser().parse_args(
            [
                "--run",
                name,
                "--model",
                "8b4",
                "--device",
                device,
                "--kind",
                kind,
                "--rounds",
                "12",
                "--steps",
                "140",
                "--lora",
                ".012",
                "--seed",
                str(seed),
            ]
        )
        if (RUNS / name).exists():
            raise FileExistsError(name)
        best = train(args, factory=factory, examples=(data, dev), on_round=early_stop)
        print(name, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial", action="store_true")
    p.add_argument("--seed", type=int, choices=[6362, 8107], default=6362)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    args = p.parse_args()
    run(args.device, getattr(torch, args.dtype), args.trial, args.seed)
