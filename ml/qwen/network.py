"""Fine-tune two genuine Qwen3-VL projections, plus a small spatial decoder."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fetch import ROOT, WORK


class LowRank(nn.Module):
    def __init__(self, inputs, outputs, rank):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, inputs))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(outputs, rank))

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B) * 2.0


class QwenTail(nn.Module):
    """Continuation from block 35 attention, with the original dequantized weights.

    All token interactions precede o_proj. The selected tokens therefore have
    the same result whether or not the remaining token rows are evaluated.
    """

    def __init__(self, rank=8):
        super().__init__()
        with np.load(WORK / "frozen-tail.npz") as weights:
            for key in weights.files:
                self.register_buffer(key, torch.from_numpy(weights[key]).float(), persistent=False)
        self.attention_lora = LowRank(4096, 2560, rank)
        self.down_lora = LowRank(9728, 2560, rank)

    @staticmethod
    def rms(x, gamma):
        return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * gamma

    def forward(self, residual, attention, enabled=True):
        h = residual + F.linear(attention, self.o_proj)
        if enabled:
            h = h + self.attention_lora(attention)
        u = self.rms(h, self.post_norm)
        v = F.silu(F.linear(u, self.gate_proj)) * F.linear(u, self.up_proj)
        z = h + F.linear(v, self.down_proj)
        if enabled:
            z = z + self.down_lora(v)
        return self.rms(z, self.norm)


def density(x, n=4):
    return F.avg_pool2d(x, n)


def project(x):
    return (density(x).flatten(1) - 0.12) * 3.0


def deform(query, flow):
    # Same units as the web renderer. The 48px version approximates a one-pixel
    # dilation/erosion in its 112px canvas with fractional cross filtering.
    n = query.shape[-1]
    u = torch.linspace(-1, 1, n, device=flow.device)
    y, x = torch.meshgrid(u, u, indexing="ij")
    grid = torch.stack((x, y), -1)[None]
    delta = F.interpolate(flow, (n, n), mode="bilinear", align_corners=True)
    return F.grid_sample(query, grid + delta.permute(0, 2, 3, 1) / 23.5, align_corners=True)


def warp(query, flow, pen):
    n = query.shape[-1]
    image = deform(query, flow)
    ink = image * torch.where(pen >= 0, 1.0, -1.0).reshape(-1, 1, 1, 1)
    near = torch.maximum(F.max_pool2d(ink, (1, 3), 1, (0, 1)), F.max_pool2d(ink, (3, 1), 1, (1, 0)))
    return (image + (near - ink) * pen.reshape(-1, 1, 1, 1) * (n / 112)).clamp(0, 1)


@torch.no_grad()
def calibrated_pen(query, flow, weight):
    # The support-only median ink ratio estimates the desired coverage. Flow
    # changes area; account for that before adding a learned width correction.
    n = query.size(1)
    x = query.flatten(0, 1)
    im = deform(x, flow)
    expected = x.sum((1, 2, 3)) * (weight / 1.2).exp().repeat_interleave(n)
    gap = expected - im.sum((1, 2, 3))
    signed = im * torch.where(gap >= 0, 1.0, -1.0).reshape(-1, 1, 1, 1)
    near = torch.maximum(
        F.max_pool2d(signed, (1, 3), 1, (0, 1)), F.max_pool2d(signed, (3, 1), 1, (1, 0))
    )
    slope = (near - signed).sum((1, 2, 3)) * (48 / 112)
    return (gap / slope.clamp_min(1.0)).clamp(-0.65, 0.9)


def stack(widths):
    return nn.Sequential(
        *(layer for a, b in zip(widths, widths[1:]) for layer in (nn.Linear(a, b), nn.Tanh()))
    )


class Legacy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = stack([360, 96, 48])
        self.decoder = stack([192, 128, 96, 72])
        raw = torch.from_numpy(np.fromfile(ROOT / "public/transfer-v1.bin", dtype="<f4"))
        nn.utils.vector_to_parameters(raw, self.parameters())
        self.requires_grad_(False)

    def encode(self, source, dest, field, weights):
        a, b = project(source.flatten(0, 1)), project(dest.flatten(0, 1))
        pair = torch.cat([a, b - a, field.flatten(0, 1) * 0.45], dim=1).view(*weights.shape, 360)
        code = self.encoder(pair)
        w = (weights / weights.sum(1, keepdim=True)).unsqueeze(2)
        return (code * w).sum(1), pair

    def forward(self, code, query):
        x = project(query.flatten(0, 1)).reshape(*query.shape[:2], 144)
        combined = torch.cat([x, code[:, None].expand(-1, query.size(1), -1)], dim=-1)
        return self.decoder(combined) * 4


class LocalAdjust(nn.Module):
    """One shared predictor over 36 local neighborhoods, with position and style."""

    def __init__(self):
        super().__init__()
        self.style = stack([101, 24])
        self.local = stack([16 + 24 + 2 + 2 + 2, 40, 2])
        nn.init.zeros_(self.local[-2].weight)
        nn.init.zeros_(self.local[-2].bias)
        x = torch.linspace(-1, 1, 6)
        y, x = torch.meshgrid(x, x, indexing="ij")
        self.register_buffer("xy", torch.stack([x, y], -1).reshape(1, 36, 2), persistent=False)

    def forward(self, style, x, prior, coarse):
        n, m = x.shape[:2]
        padded = F.pad(x.reshape(-1, 12, 12), (1, 1, 1, 1))
        # Each location reads a 4x4 neighborhood in the 12x12 coverage raster.
        patches = padded.unfold(1, 4, 2).unfold(2, 4, 2).reshape(-1, 36, 16)
        z = self.style(style)[:, None, :].expand(-1, m, -1).reshape(-1, 1, 24).expand(-1, 36, -1)
        inputs = torch.cat(
            [
                patches,
                z,
                self.xy.expand(n * m, -1, -1),
                prior.reshape(-1, 2, 36).transpose(1, 2) * 0.35,
                coarse.reshape(-1, 2, 36).transpose(1, 2),
            ],
            dim=-1,
        )
        return self.local(inputs).transpose(1, 2).reshape(n, m, 72) * 1.35


class Decoder(nn.Module):
    def __init__(self, calibrated=True, local=False):
        super().__init__()
        self.calibrated = calibrated
        self.layers = stack([144 + 48 + 48 + 4 + 1, 160, 112, 73])
        nn.init.zeros_(self.layers[-2].weight)
        nn.init.zeros_(self.layers[-2].bias)
        self.adjust = LocalAdjust() if local else None

    def forward(self, z, code, base, weight, query, prior):
        m = query.size(1)
        x = project(query.flatten(0, 1)).reshape(-1, m, 144)
        style = torch.cat([z, code, base, weight[:, None]], dim=1)
        delta = self.layers(torch.cat([x, style[:, None].expand(-1, m, -1)], dim=-1))
        coarse = delta[:, :, :72]
        correction = self.adjust(style, x, prior, coarse) if self.adjust is not None else 0.0
        flow = (prior + coarse * 2.5 + correction).clamp(-5, 5).reshape(-1, 2, 6, 6)
        if self.calibrated:
            prior_pen = calibrated_pen(query, flow, weight)
            pen = (prior_pen + delta[:, :, 72].flatten() * 0.14).clamp(-0.72, 0.98)
        else:
            pen = (weight[:, None] + delta[:, :, 72] * 0.48).clamp(-0.72, 0.98).flatten()
        return flow, pen


class Teacher(nn.Module):
    def __init__(self, rank=8, calibrated=True, local=False):
        super().__init__()
        self.qwen = QwenTail(rank)
        self.readout = stack([2560, 48])
        self.decoder = Decoder(calibrated, local)
        self.register_buffer("center", torch.zeros(2560))
        self.register_buffer("spread", torch.ones(2560))

    @staticmethod
    def pool(hidden):
        return hidden[:, :-1].mean(1) * 0.8 + hidden[:, -1] * 0.2

    def calibrate(self, refs):
        f = self.pool(refs)
        self.center.copy_(f.mean(0))
        self.spread.copy_(f.std(0).clamp_min(0.12))

    def embed(self, residual, attention, enabled=True):
        h = self.qwen(residual, attention, enabled)
        return self.readout(((self.pool(h) - self.center) / self.spread).clamp(-4.0, 4.0) * 0.45)

    def forward(self, batch, mode="full"):
        z = self.embed(batch["residual"], batch["attention"], enabled=mode != "frozen")
        if mode == "shuffled":
            z = z.roll(2, 0)
        if mode == "zero":
            z = torch.zeros_like(z)
        flow, pen = self.decoder(
            z, batch["code"], batch["base"], batch["weight"], batch["query"], batch["prior"]
        )
        return flow, pen, z
