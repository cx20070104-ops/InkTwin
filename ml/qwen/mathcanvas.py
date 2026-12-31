"""Compare the differentiable training renderer with production Canvas rendering."""

import subprocess, json
import torch
import numpy as np
from mathdata import HERE, CHARS, ROOT
from mathstroke import Pen, errors


def render(q, params, *, research=False):
    path = (HERE.parent / "research/symbols" if research else HERE) / "canvas"
    path.mkdir(exist_ok=True)
    items = [
        [CHARS[int(c)], v]
        for c, v in zip(q.flatten().tolist(), params.reshape(-1, 7).tolist(), strict=True)
    ]
    (path / "cases.json").write_text(json.dumps(items, allow_nan=False))
    subprocess.run(
        ["node", "tests/math-pen.mjs", *(["--research"] if research else [])], cwd=ROOT, check=True
    )
    return (
        torch.from_numpy(np.fromfile(path / "alpha.bin", np.uint8))
        .reshape(len(items), 1, 48, 48)
        .float()
        / 255.0
    )


def check():
    torch.set_num_threads(3)
    engine = Pen()
    q = torch.arange(len(CHARS)).repeat(4)
    p = engine.parameters_for(
        torch.tensor(
            [
                [0] * 7,
                [0.32, -0.54, 0.24, 0.28, 0.32, -0.2, 0.18],
                [-0.19, 0.2, -0.6, -0.34, -0.31, 0.5, -0.5],
                [0.4, -0.4, -0.34, 0.57, -0.45, -0.3, 0.3],
            ]
        ).repeat_interleave(len(CHARS), 0)
    )
    golden = render(q, p)
    simulated = engine(q, p)
    e = errors(simulated, golden)
    report = {k: [float(x.mean()), float(x.max())] for k, x in e.items()}
    report["pixel_mae"] = float((simulated - golden).abs().mean())
    report["base_density"] = float(e["density"][:62].mean())
    print(report)
    (HERE / "canvas" / "render-parity.json").write_text(json.dumps(report, indent=2))
    assert report["density"][0] < 0.014 and report["shape"][0] < 0.012


if __name__ == "__main__":
    check()
