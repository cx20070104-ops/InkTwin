"""Auxiliary character classifier. No OCR labels from dev or test are used.

Its parameters stay frozen when supervising Qwen. PP-OCRv5 is a separate
reader used only to evaluate the generated images, never a gradient target.
"""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fetch import WORK
from corpus import data, TRAIN

ROOT = WORK / "content"


def block(a, b, stride):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Reader(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.trunk = nn.Sequential(
            block(1, 24, 2), block(24, 32, 1), block(32, 48, 2),
            block(48, 48, 1), block(48, 64, 2), block(64, 64, 1),
            block(64, 80, 2), nn.Flatten(),
            nn.Linear(80 * 3 * 3, 256, bias=False), nn.BatchNorm1d(256),
        )
        self.head = nn.Linear(256, n)

    def forward(self, x):
        return self.head(self.trunk((x - 0.18) * 3.0))


@torch.no_grad()
def augment(x, rng):
    # Include lighter / heavier ink and changes in scale, angle and slant.
    n = len(x)
    noise = rng.uniform(-1, 1, (n, 2, 3)) * [[.11, .14, .063], [.083, .10, .063]]
    mat = torch.as_tensor((noise + np.eye(2, 3)).astype("f"), device=x.device)
    u = torch.linspace(-1, 1, 48, device=x.device)
    y, z = torch.meshgrid(u, u, indexing="ij")
    grid = torch.stack([z, y, torch.ones_like(y)], -1).reshape(-1, 3)
    xy = torch.matmul(grid[None], mat.transpose(1, 2)).reshape(n, 48, 48, 2)
    a = F.grid_sample(x, xy, align_corners=True)
    strength = torch.as_tensor(rng.uniform(-.22, .33, (n, 1, 1, 1)).astype("f"), device=x.device)
    signed = torch.where(strength < 0, -a, a)
    return a + strength * (F.max_pool2d(signed, 3, 1, 1) - signed)


def train(args):
    start = time.monotonic()
    device = args.device
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dest = ROOT / args.run
    dest.mkdir(parents=True, exist_ok=False)
    chars, faces = data("train")
    n = len(chars)
    # Hold out one of the *training* fonts as an internal style check.
    valid = TRAIN[-1]
    x = np.stack([faces[k] for k in TRAIN if k != valid]).reshape(-1, 1, 48, 48)
    x = torch.as_tensor(x, device=device)
    check = torch.as_tensor(faces[valid][:, None], device=device)
    model = Reader(n).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.03)
    cycle = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=(len(x)+args.batch-1)//args.batch,
        pct_start=.15, div_factor=5, final_div_factor=50,
    )
    history = []
    best = -1
    print("train", len(x), "labels", n, "check", valid, "device", device, flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        losses, counts = [], []
        for i in range(0, len(x), args.batch):
            ids = torch.as_tensor(order[i:i+args.batch], device=device)
            inp = augment(x.index_select(0, ids), rng)
            opt.zero_grad(set_to_none=True)
            logits = model(inp)
            target = ids % n
            loss = F.cross_entropy(logits, target, label_smoothing=.015)
            loss.backward()
            opt.step()
            cycle.step()
            counts.append((logits.detach().argmax(1)==target).sum())
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(images) for images in check.split(args.batch)])
            correct = (out.argmax(1)==torch.arange(n, device=device)).sum().item()
        record = dict(epoch=epoch, loss=float(torch.stack(losses).mean()),
                      train=float(torch.stack(counts).sum())/len(x),
                      check=correct/n, correct=int(correct), accepted=correct>best)
        if correct > best:
            best = correct
            torch.save(dict(chars=chars, model=model.state_dict(), epoch=epoch), dest / "best.pt")
        history.append(record)
        (dest / "report.json").write_text(json.dumps(dict(
            training_fonts=TRAIN[:-1], check_font=valid, config=vars(args), classes=n,
            train_images=len(x), history=history,
        ), indent=2))
        print(round(time.monotonic()-start,1), record, flush=True)


def load(run, chars, device):
    saved = torch.load(ROOT / run / "best.pt", map_location="cpu", weights_only=True)
    if chars != saved["chars"]:
        raise ValueError("Mismatched supervised character set")
    model = Reader(len(chars))
    model.load_state_dict(saved["model"])
    return model.to(device).eval().requires_grad_(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=722)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    train(p.parse_args())
