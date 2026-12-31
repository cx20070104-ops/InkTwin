"""Prepare paired references and generate strictly disjoint new-character tasks."""

import argparse
import hashlib
import numpy as np
import torch
import onnxruntime as ort
from corpus import BASE, K, data, tasks, transform, nearest
from fetch import REV, ROOT, WORK
from network import Legacy


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def fit_samples(flow, legacy, x, y):
    if x.shape != y.shape or x.ndim != 4 or x.shape[-2:] != (48, 48):
        raise ValueError("Unaligned sample pairs")
    n, support_size = x.shape[:2]
    pairs = np.stack([x, y], axis=2).reshape(-1, 2, 48, 48)
    fields = np.concatenate(
        [flow.run(None, {"pairs": pairs[i : i + 48]})[0] for i in range(0, len(pairs), 48)]
    ).reshape(n, support_size, 72)
    norm = np.abs((x - y).reshape(n, support_size, 16, 3, 16, 3).mean((3, 5))).mean((2, 3))
    weights = np.clip(1.45 - 3 * norm, 0.25, 1.0)
    pen = np.log((y.sum((2, 3)) + 1) / (x.sum((2, 3)) + 1))
    pen = (np.median(pen, axis=1) * 1.2).clip(-0.52, 0.85)
    with torch.no_grad():
        code, pair = legacy.encode(
            torch.from_numpy(x[:, :, None]),
            torch.from_numpy(y[:, :, None]),
            torch.from_numpy(fields),
            torch.from_numpy(weights),
        )
    return dict(code=code.numpy(), pair=pair.numpy(), confidence=weights, weight=pen)


def prepare(split, count=40, paired=False):
    chars, tiles = data(split)
    refs, sources, bases, indices, params, labels = [], [], [], [], [], []
    cache = {"attention": [], "residual": [], "reference": []}
    rng = np.random.default_rng(918)
    for i, (name, idx, query, p) in enumerate(tasks(split, chars, count, paired)):
        y = transform(tiles[name][idx], p)
        with np.load(WORK / f"features-{split}/{i:05}.npz") as f:
            if f["key"].item() != hashlib.sha256(REV.encode() + y.tobytes()).hexdigest():
                raise ValueError(f"Incorrect cached Qwen features at {split} {i}")
            for k in cache:
                cache[k].append(f[k])
        base = nearest(tiles, idx, y)
        if split == "train" and rng.random() < 0.45:
            base = rng.choice(BASE).item()
        if query is not None:
            assert not set(query) & set(idx)
        refs.append(y)
        sources.append(tiles[base][idx])
        indices.append(idx)
        bases.append(base)
        labels.append(name)
        params.append(p)
    x, y = np.stack(sources), np.stack(refs)
    fitted = fit_samples(session(ROOT / "public/flow.onnx"), Legacy(), x, y)
    suffix = "-paired" if paired and split == "train" else ""
    np.savez(
        WORK / f"episodes-{split}{suffix}.npz",
        **cache,
        **fitted,
        supports=y,
        names=labels,
        bases=bases,
        idx=indices,
        params=params,
        chars=chars,
    )
    print(split, len(refs), "episodes", dict(zip(*np.unique(bases, return_counts=True))), flush=True)


class Episodes:
    def __init__(self, split, device, need_qwen=True, paired=False):
        self.chars, self.tiles = data(split)
        self.device = device
        self.legacy = Legacy().to(device)
        self.split = split
        self.shared = {}
        self.paired = paired and split == "train"
        suffix = "-paired" if self.paired else ""
        with np.load(WORK / f"episodes-{split}{suffix}.npz") as f:
            assert self.chars == f["chars"].item()
            self.names, self.bases, self.idx, self.params, self.supports = (
                f[k] for k in ("names", "bases", "idx", "params", "supports")
            )
            keys = ["code", "pair", "confidence", "weight"]
            if need_qwen:
                keys += ["residual", "attention", "reference"]
            for k in keys:
                self.shared[k] = torch.from_numpy(f[k]).float().to(device)
        src = [BASE.index(n) for n in self.bases]
        self.shared["base"] = torch.eye(len(BASE))[src].to(device)
        if split == "train":
            excluded = self.idx
            if self.paired:
                half = len(self) // 2
                assert np.array_equal(self.names[:half], self.names[half:])
                assert np.array_equal(self.params[:half], self.params[half:])
                excluded = np.concatenate([self.idx, np.roll(self.idx, half, axis=0)], axis=1)
                assert all(len(np.unique(row)) == 2 * K for row in excluded)
            self.choices = np.stack([np.setdiff1d(np.arange(len(self.chars)), i) for i in excluded])
        else:
            self.queries = np.stack([q for _, _, q, _ in tasks(split, self.chars)])
            self.labels = ["".join(self.chars[j] for j in row) for row in self.queries]
            assert all(not set(a) & set(b) for a, b in zip(self.idx, self.queries))

    def __len__(self):
        return len(self.names)

    @torch.no_grad()
    def batch(self, indices, queries):
        key = torch.tensor(indices, device=self.device, dtype=torch.long)
        result = {k: v.index_select(0, key) for k, v in self.shared.items()}
        x = np.stack([self.tiles[self.bases[i]][q] for i, q in zip(indices, queries)])
        y = np.stack(
            [transform(self.tiles[self.names[i]][q], self.params[i]) for i, q in zip(indices, queries)]
        )
        result["query"] = torch.from_numpy(x[:, :, None]).to(self.device)
        result["truth"] = torch.from_numpy(y.reshape(-1, 1, 48, 48)).to(self.device)
        if self.split == "train":
            result["char_index"] = torch.as_tensor(
                np.asarray(queries).reshape(-1), dtype=torch.long, device=self.device
            )
        result["prior"] = self.legacy(result["code"], result["query"])
        return result

    def draw(self, rng, batch=6, queries=12):
        assert self.split == "train"
        if self.paired:
            if batch % 2:
                raise ValueError("Paired training needs an even batch")
            styles = rng.choice(np.unique(self.names), batch // 2, replace=False)
            first = [rng.choice(np.flatnonzero(self.names[: len(self) // 2] == s)) for s in styles]
            indices = np.r_[first, np.asarray(first) + len(self) // 2]
        else:
            indices = rng.choice(len(self), batch, replace=False)
        q = [rng.choice(self.choices[i], queries, replace=False) for i in indices]
        return self.batch(indices, q)

    def fixed(self):
        return self.batch(np.arange(len(self)), self.queries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev", "test", "fit"], default="fit")
    parser.add_argument("--sets", type=int, default=40)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for split in ("dev", "train") if args.split == "fit" else [args.split]:
        prepare(split, args.sets, args.paired)
