"""Differentiable distance-field rasterizer for InkTwin's own vector paths.

The web renderer applies the same seven parameters to the original curves.
No arbitrary pixels or extra strokes can be hallucinated by the style head.
"""

import json
import re
import subprocess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mathdata import ROOT, HERE, CHARS

BASE = [0.056, 0.107, 1.0, -0.02, 1.0, 0.0, 0.0]
RANGE = [0.043, 0.29, 0.32, 0.14, 0.145, 0.053, 0.053]
SCALE = 5


def curves(data):
    tokens = iter(re.findall(r"[A-Za-z]|-?\d+(?:\.\d+)?", data))
    result = []

    def point():
        return np.array([float(next(tokens)), float(next(tokens))])

    t = np.linspace(0.0, 1.0, 65)[:, None]
    for op in tokens:
        if op == "M":
            result.append([point()])
            continue
        if op not in "LQC":
            raise ValueError("Unsupported path command " + op)
        control = [result[-1][-1]] + [point() for _ in range("LQC".index(op) + 1)]
        while len(control) > 1:
            control = [(1 - t) * a + t * b for a, b in zip(control, control[1:])]
        result[-1].extend(control[0][1:])
    return [np.asarray(line) for line in result]


def prepare():
    import cv2

    # Read the actual production paths and dimensions, with Node's TS support.
    code = (
        """import {metrics} from './src/math/box.ts';import {paths} from './src/math/paths.ts';
    console.log(JSON.stringify(Array.from('%s',c=>[c,metrics(c),paths[c]])))"""
        % CHARS
    )
    rows = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", code], cwd=ROOT))
    fields = []
    ems = []
    for c, box, path in rows:
        assert c == CHARS[len(fields)]
        span = np.array([box["w"], box["h"]])
        em = 36.0 / max(span)
        size = 48 * SCALE
        image = np.ones((size, size), dtype="uint8")
        lines = [
            np.rint((p / 100 - 0.5) * span * em * SCALE + (size - 1) * 0.5).astype("int32")
            for p in curves(path)
        ]
        cv2.polylines(image, lines, False, 0, 1)
        distance = cv2.distanceTransform(image, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / SCALE
        fields.append(distance)
        ems.append(em)
    # Use 2x subpixel sampling. The full-resolution grid is only built once.
    fields = np.stack([cv2.resize(x, (96, 96), interpolation=cv2.INTER_LINEAR) for x in fields])
    np.savez(HERE / "fields.npz", fields=fields, em=np.asarray(ems, "f"), chars=CHARS)


class Pen(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        with np.load(HERE / "fields.npz") as bundle:
            if bundle["chars"].item() != CHARS:
                raise ValueError("Symbol ordering mismatch")
            self.register_buffer("field", torch.from_numpy(bundle["fields"])[:, None])
            self.register_buffer("em", torch.from_numpy(bundle["em"]))
        self.register_buffer("base", torch.tensor(BASE))
        self.register_buffer("span", torch.tensor(RANGE))
        axis = torch.linspace(-23.5, 23.5, 48)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("x", x)
        self.register_buffer("y", y)
        self.to(device)

    def parameters_for(self, delta):
        p = self.base + self.span * delta
        return torch.cat((p[..., :1].clamp(0.026, 0.099), p[..., 1:]), -1)

    def forward(self, ids, p):
        # Matrix order exactly matches translate, rotate, transform in math/draw.ts.
        ids = ids.reshape(-1)
        weight, shear, aspect, angle, sy, tx, ty = p.reshape(-1, 7, 1, 1).unbind(1)
        em = self.em[ids, None, None]
        x, y = self.x - tx * em, self.y - ty * em
        c, s = angle.cos(), angle.sin()
        v = (-s * x + c * y) / sy
        u = (c * x + s * y + shear * v) / aspect
        # Sample distance to the centerline, then choose pen width analytically.
        grid = torch.stack((u, v), -1) / 23.75
        d = F.grid_sample(
            self.field.index_select(0, ids), grid, align_corners=True, padding_mode="border"
        )
        alpha = (0.5 + (weight * em)[:, None] * 0.5 - d).clamp(0, 1)
        inside = grid.abs().amax(-1) <= 1
        return alpha * inside[:, None]


def pooled(x):
    return F.avg_pool2d(x, 4).flatten(1)


def errors(a, b):
    u, v = pooled(a), pooled(b)
    density = (u - v).abs().mean(-1)
    mass = (u - v).mean(-1).abs()
    u = u - u.mean(1, keepdim=True)
    v = v - v.mean(1, keepdim=True)
    shape = 1 - F.cosine_similarity(u, v)
    score = 0.52 * shape + 0.40 * density + 0.08 * mass
    return dict(score=score, shape=shape, density=density, ink=mass)


if __name__ == "__main__":
    prepare()
    engine = Pen()
    sample = engine(torch.arange(len(CHARS)), engine.base.expand(len(CHARS), -1))
    assert sample.shape == (len(CHARS), 1, 48, 48)
    print(sample.shape, sample.flatten(1).sum(1).min().item(), sample.flatten(1).sum(1).max().item())
