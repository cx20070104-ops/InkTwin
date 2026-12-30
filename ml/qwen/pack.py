"""Export the student's two encoders + shared decoder and an independent JS fixture."""

import argparse
import json
import hashlib
import numpy as np
import torch
from distill import load_student
from network import Legacy
from fetch import ROOT


@torch.no_grad()
def pack(run):
    model = load_student(run)
    if model.decoder.adjust is None:
        raise ValueError("This web format requires the local refinement network")
    flat = np.concatenate([p.numpy().ravel() for p in model.parameters()]).astype("<f4")
    path = ROOT / "public/refine-v1.bin"
    flat.tofile(path)
    print("Export", len(flat), path.stat().st_size, hashlib.sha256(flat.tobytes()).hexdigest())
    for name, p in model.named_parameters():
        print(name, tuple(p.shape))

    def vector(n, step, shift):
        return ((torch.arange(n) * step + shift) % 251).float() / 250.0

    a, b = [vector(16 * 2304, w, j).reshape(1, 16, 1, 48, 48) for w, j in [(13, 3), (7, 5)]]
    f = vector(16 * 72, 11, 2).reshape(1, 16, 72) * 2.0 - 1.0
    w = vector(16, 19, 21)[None] + 0.25
    query = vector(2304, 19, 1).reshape(1, 1, 1, 48, 48)
    legacy = Legacy()
    code, pair = legacy.encode(a, b, f, w)
    batch = dict(
        pair=pair,
        confidence=w,
        code=code,
        base=torch.eye(4)[1:2],
        weight=torch.tensor([-0.077]),
        query=query,
        prior=legacy(code, query),
    )
    flow, pen, z = model(batch)
    ref = dict(
        style=z.flatten().tolist(), field=flow.flatten().tolist(), pen=pen.item(), parameters=len(flat)
    )
    (ROOT / "tests/refine-reference.json").write_text(json.dumps(ref, indent=2) + chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True)
    pack(parser.parse_args().student)
