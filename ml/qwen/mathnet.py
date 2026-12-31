"""Reference-conditioned, bounded vector pen for digits and variables."""

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mathdata import HERE, SPEC, CHARS, rows
from mathstroke import pooled, errors
from network import LowRank, QwenTail, Teacher, stack
from fetch import WORK, REV

REVISIONS = {
    "4b": REV,
    "8b4": "defcdea7cc7a4b0858fea563cbbce171d328e457",
    "8b": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
}


class Tail(QwenTail):
    """Reuse the last attention+MLP path at either Qwen3-VL width."""

    def __init__(self, model):
        nn.Module.__init__(self)
        if model == "4b":
            path = WORK / "frozen-tail.npz"
        elif model in ("8b", "8b4"):
            path = HERE / f"{model}-tail.npz"
        else:
            raise ValueError(model)
        self.revision = REVISIONS[model]
        with np.load(path) as weights:
            if model != "4b" and weights["revision"].item() != self.revision:
                raise ValueError("Tail revision mismatch")
            for name in ["o_proj", "up_proj", "down_proj", "gate_proj", "post_norm", "norm"]:
                self.register_buffer(name, torch.from_numpy(weights[name]).float(), persistent=False)
        self.width = self.o_proj.shape[0]
        if self.width != {"4b": 2560, "8b": 4096, "8b4": 4096}[model]:
            raise ValueError("Unexpected width")
        self.attention_lora = LowRank(self.o_proj.shape[1], self.width, 8)
        self.down_lora = LowRank(self.down_proj.shape[1], self.width, 8)


class Examples:
    def __init__(self, part, device, model=None):
        self.part = part
        self.device = device
        self.names = [r["key"] for r in rows(part)]
        self.n = len(self.names)

        def tensor(x):
            return torch.as_tensor(x, device=device)

        with np.load(HERE / (part + ".npz")) as data:
            if (
                data["letters"].item() != CHARS
                or data["spec"].item() != hashlib.sha256(SPEC.read_bytes()).hexdigest()
            ):
                raise ValueError("Corpus mismatch")
            for k in ["support", "valid", "query", "face"]:
                setattr(self, k, tensor(data[k]).long())
            self.images = tensor(data["images"])
            if model == "4b":
                if data["revision"].item() != REV:
                    raise ValueError("Wrong 4b revision")
                self.memory(data)
        ids = torch.arange(len(self.images), device=device)
        self.support_images = self.target(ids, self.support)
        if model in ("8b", "8b4"):
            with np.load(HERE / (model + "-" + part + ".npz")) as data:
                if data["revision"].item() != REVISIONS[model]:
                    raise ValueError("Wrong Qwen version")
                if data["support_sha"].item() != self.support_sha():
                    raise ValueError("Wrong Qwen references")
                self.memory(data)
        if self.support.shape[1] != 16 or self.valid.shape[1] != 8 or self.query.shape[1] != 38:
            raise ValueError("Unexpected partition")
        combined = torch.cat((self.support, self.valid, self.query), 1)
        if not (combined.sort(1).values == torch.arange(len(CHARS), device=device)).all():
            raise ValueError("Reference leaked")

    def support_sha(self):
        return hashlib.sha256(
            (self.support_images.cpu().numpy() * 255).round().astype("uint8").tobytes()
        ).hexdigest()

    def memory(self, data):
        for k in ["residual", "attention", "reference"]:
            setattr(self, k, torch.from_numpy(data[k]).float().to(self.device))

    def target(self, ids, q):
        return self.images[ids[:, None], q].reshape(-1, 1, 48, 48).float() / 255.0

    def summaries(self, engine):
        # 12x12 coverage of the pen and specimen, plus centered differences.
        ref = pooled(self.support_images)
        self.shape = pooled(
            engine(torch.arange(len(CHARS), device=self.device), engine.base.expand(len(CHARS), -1))
        )
        src = self.shape[self.support.flatten()]

        def moments(x):
            m = x.view(-1, 12, 12)
            s = m.sum((1, 2)).clamp_min(1.0)
            z = torch.linspace(-1, 1, 12, device=x.device)
            y, u = torch.meshgrid(z, z, indexing="ij")
            return torch.stack(
                [
                    s / 16,
                    (m * u).sum((1, 2)) / s,
                    (m * y).sum((1, 2)) / s,
                    (m * u * u).sum((1, 2)) / s,
                    (m * y * y).sum((1, 2)) / s,
                    (m * u * y).sum((1, 2)) / s,
                ],
                1,
            )

        self.signal = torch.cat(
            (src * 2, (ref - src) * 2.5, (moments(ref) - moments(src)) * 4), 1
        ).reshape(len(self.images), 16, -1)
        return self

    def draw(self, rng, batch, n):
        # Contrast different writers on *exactly* the same unseen symbols.
        episode = rng.integers(len(self.images) // self.n)
        ids = torch.tensor(
            rng.choice(self.n, batch, replace=False) + episode * self.n,
            device=self.device,
            dtype=torch.long,
        )
        subset = torch.tensor(rng.choice(38, n, replace=False), device=self.device, dtype=torch.long)
        q = self.query[ids][:, subset]
        return ids, q, self.target(ids, q)


class SymbolNet(nn.Module):
    def __init__(self, kind="joint", model="4b", tail=None):
        super().__init__()
        self.kind = kind
        self.model = model if kind != "student" else "student"
        if kind in ("joint", "frozen", "vision"):
            self.qwen = Tail(model) if tail is None else tail
            self.qwen.requires_grad_(kind != "frozen")
            self.project = stack([self.qwen.width, 32])
            self.register_buffer("center", torch.zeros(self.qwen.width))
            self.register_buffer("spread", torch.ones(self.qwen.width))
        if kind != "vision":
            self.ink = stack([294, 48, 32])
        # Equal capacity after pooling for all encoders.
        self.style = stack([64 if kind in ("joint", "frozen") else 32, 32])
        self.head = nn.Sequential(
            nn.Linear(32 + 144, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh(), nn.Linear(48, 7), nn.Tanh()
        )
        nn.init.zeros_(self.head[-2].weight)
        nn.init.zeros_(self.head[-2].bias)

    @torch.no_grad()
    def calibrate(self, examples):
        if not hasattr(self, "qwen"):
            return None
        q = Teacher.pool(examples.reference)
        self.center.copy_(q.mean(0))
        self.spread.copy_(q.std(0).clamp_min(0.12))
        h = self.qwen(examples.residual[:6], examples.attention[:6], False)
        parity = F.cosine_similarity(h, examples.reference[:6], dim=-1).mean().item()
        if not np.isfinite(parity) or parity < 0.999:
            raise ValueError(f"Wrong Qwen tail {parity}")
        return parity

    def encode(self, d, ids, mode="full"):
        z = []
        if hasattr(self, "ink"):
            z.append(self.ink(d.signal[ids]).mean(1))
        if hasattr(self, "qwen"):
            h = self.qwen(d.residual[ids], d.attention[ids], mode != "off")
            q = ((Teacher.pool(h) - self.center) / self.spread).clamp(-4, 4)
            z.append(self.project(q * 0.22))
        return self.style(torch.cat(z, dim=1))

    def decode(self, d, z, q):
        style = z[:, None].expand(-1, q.shape[1], -1)
        return self.head(torch.cat([style, (d.shape[q] - 0.10) * 2], dim=-1))

    def forward(self, d, ids, q, mode="full"):
        z = self.encode(d, ids, mode)
        if mode == "shuffle":
            raise ValueError("Use mathscore.shuffle for same-letter permutations")
        if mode == "mean":
            z = torch.zeros_like(z)
        return self.decode(d, z, q)


def contrast(a, b, n, q):
    # Use the same text for every writer. Do not use the held-out readers.
    def project(x):
        h = pooled(x).reshape(n, q, 144)
        return F.normalize(h - h.mean(-1, keepdim=True), dim=-1)

    pred, true = project(a), project(b)
    # Remove the common letterform. A style-independent output cannot score well.
    pred = F.normalize((pred - pred.mean(0, keepdim=True)).flatten(1), dim=1, eps=0.01)
    true = F.normalize((true - true.mean(0, keepdim=True)).flatten(1), dim=1, eps=0.01)
    score = pred @ true.T / 0.21
    idx = torch.arange(n, device=a.device)
    return (F.cross_entropy(score, idx) + F.cross_entropy(score.T, idx)) * 0.5


def objective(d, net, engine, ids, query, truth, settings, teacher=None):
    delta = net(d, ids, query)
    q = engine.parameters_for(delta)
    image = engine(query, q)
    m = errors(image, truth)
    loss = (
        m["score"].mean()
        + settings["anchor"] * delta.square().mean()
        + settings["mass"] * m["ink"].mean()
    )
    if settings["contrast"]:
        loss = loss + settings["contrast"] * contrast(image, truth, *query.shape)
    if teacher is not None:
        guide = teacher[ids[:, None], query]
        loss = loss + settings["mentor"] * F.smooth_l1_loss(delta, guide, beta=0.2)
    return loss, m["score"].mean()
