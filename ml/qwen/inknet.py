"""Writer-conditioned candidate ranking and a bounded, per-path affine map.

Research only. This head operates on ordered real strokes from the training
writer gallery. It is independent of the public browser's image-only network.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from network import Teacher
from inkbank import K


class InkModel(nn.Module):
    def __init__(self, kind, device):
        super().__init__()
        self.kind = kind
        if kind != "motion":
            from evaluate import load_teacher

            self.qwen = load_teacher("teacher03", "cpu").qwen
            self.qwen.requires_grad_(kind != "frozen")
            self.projection = nn.Sequential(nn.Linear(2560, 24), nn.Tanh())
            self.register_buffer("center", torch.zeros(2, 2560))
            self.register_buffer("spread", torch.ones(2, 2560))
        width = (0 if kind == "motion" else 24) + (0 if kind == "image" else 15)
        self.writer = nn.Sequential(nn.Linear(width * 2, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh())
        self.score = nn.Sequential(
            nn.Linear(32 + 22, 48), nn.Tanh(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 7)
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        self.register_buffer("scale", torch.tensor([0.12, 0.21, 0.14, 0.12, 0.06, 0.06]))
        self.to(device)

    @torch.no_grad()
    def calibrate(self, d):
        if self.kind == "motion":
            return 1.0
        b = d.reference.flatten(0, 1)
        z = Teacher.pool(b).reshape(-1, 2, 2560)
        self.center.copy_(z.mean(0))
        self.spread.copy_(z.std(0).clamp_min(0.12))
        h = self.qwen(d.residual[0], d.attention[0], False)
        same = float(F.cosine_similarity(h, d.reference[0], dim=-1).mean())
        if same < 0.999:
            raise RuntimeError("Qwen cache parity failed")
        return same

    def encode(self, d, ids, enable=True):
        sources = []
        if self.kind != "motion":
            hidden = self.qwen(
                d.residual.index_select(0, ids).flatten(0, 1),
                d.attention.index_select(0, ids).flatten(0, 1),
                enable,
            )
            pooled = Teacher.pool(hidden).reshape(-1, 2, 2560)
            normalized = ((pooled - self.center) / self.spread).clamp(-3, 3)
            sources.append(self.projection(normalized * 0.24))
        if self.kind != "image":
            sources.append(d.signals.index_select(0, ids))
        return self.writer(torch.cat(sources, dim=-1).flatten(1))

    def forward(self, code, features):
        z = code[:, None, None, :].expand(-1, features.shape[1], K, -1)
        y = self.score(torch.cat([z, features], dim=-1))
        # Use the gallery prior to break ties and regularize the choices.
        return y[..., 0] - features[..., -1] * 1.3, y[..., 1:].tanh() * self.scale


def inverse(parameters):
    # Parameters describe a forward affine map of the *pen trajectory*.
    # For raster loss only, sample the image at the inverse locations.
    a, b, c, d, x, y = parameters.unbind(-1)
    a, d = 1 + a, 1 + d
    det = a * d - b * c
    return torch.stack([d, -b, b * y - d * x, -c, a, c * x - a * y], -1).reshape(-1, 2, 3) / det.reshape(
        -1, 1, 1
    )


def transformed(source, params):
    src = source.reshape(-1, 1, 48, 48)
    return F.grid_sample(
        src,
        F.affine_grid(inverse(params.reshape(-1, 6)), src.shape, align_corners=True),
        align_corners=True,
    )


class TensorData:
    def __init__(self, table, device, training=False):
        self.han = table.han
        self.count = len(table.writers)
        self.width = len(table.labels)
        self.device = device
        keys = ["features", "signals"] + (
            ["residual", "attention", "reference"] if hasattr(table, "residual") else []
        )
        if training:
            keys += ["prototype", "truth", "rankcost", "valid"]
        for key in keys:
            a = getattr(table, key)
            if key in ("prototype", "truth"):
                a = a.astype("f") / 255
            setattr(self, key, torch.as_tensor(a, dtype=torch.float32, device=device))

    def train_batch(self, net, rng, batch, queries, settings):
        def ids(a):
            return torch.tensor(a, device=self.device, dtype=torch.long)

        writers = ids(rng.choice(self.count, batch, replace=False))
        # Balance tasks so that frequent Han examples cannot crowd out symbols.
        q = ids(
            np.concatenate(
                [
                    rng.integers(0, self.han, (batch, queries // 2)),
                    rng.integers(self.han, self.width, (batch, queries - queries // 2)),
                ],
                1,
            )
        )
        w = writers[:, None]
        z = net.encode(self, writers)
        logits, params = net(z, self.features[q])
        cost = self.rankcost[w, q]
        valid = self.valid[w, q]

        def average(x):
            return (x * valid).sum() / valid.sum().clamp_min(1)

        label = F.softmax(-cost / 0.12, dim=-1)
        rank = average(-(label * logits.log_softmax(-1)).sum(-1))
        expected = average((cost * logits.softmax(-1)).sum(-1))
        # The nearest path gets geometric supervision, together with the
        # medoid. No oracle choice is available in dev, test or inference.
        which = torch.where(
            torch.rand(q.shape, device=q.device) < 0.5, cost.argmin(-1), torch.zeros_like(q)
        )
        coeff = params.gather(2, which[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        current = transformed(self.prototype[q, which], coeff)
        truth = self.truth[w, q].reshape(-1, 1, 48, 48)

        def shape(n):
            a, b = map(lambda x: F.avg_pool2d(x, n).flatten(1), (current, truth))
            return average((1 - F.cosine_similarity(a, b)).reshape(q.shape))

        geo = shape(4) + 0.45 * shape(2) + 0.2 * shape(8)
        total = (
            rank
            + 0.8 * expected
            + settings["geometry"] * geo
            + settings["anchor"] * coeff.square().mean()
        )
        return total, rank, geo


def content_prior(table, device):
    # Screen only gallery items, without any access to evaluation targets.
    # v4 can advise generation. v5 remains independent for acceptance.
    from proofread import reader_v4
    from inkmetrics import run_ocr

    n = table.han
    text = np.array(list(table.labels[:n]))[:, None]
    guessed = run_ocr(*reader_v4(), table.prototype[:n].reshape(-1, 48, 48) / 255.0).reshape(n, K)
    mask = np.zeros((len(table.labels), K), dtype="f")
    mask[:n] = np.where(text == guessed, 0.43, -20.0)
    mask[:n, 0] = np.maximum(0.0, mask[:n, 0])
    # Math symbols have fewer pen lifts and few class-independent signals.
    # Fall back to the representative path on uncertain predictions.
    mask[n:, 1:] = -1.1
    return torch.tensor(mask, device=device)


@torch.no_grad()
def predict(model, d, shuffle=False, enabled=True, guard=None):
    model.eval()
    z = torch.cat([model.encode(d, w, enabled) for w in torch.arange(d.count, device=d.device).split(8)])
    if shuffle:
        z = z.roll(1, 0)
    logits, params = model(z, d.features[None].expand(d.count, -1, -1, -1))
    if guard is not None:
        logits = logits + guard
    which = logits.argmax(-1)
    coeff = params.gather(2, which[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
    if guard is not None:
        coeff[:, : d.han] *= 0.55
        coeff[:, d.han :] *= 0.35
    return which.cpu().numpy(), coeff.cpu().numpy()
