"""Recover the real 4-bit 8B prefix for a full-size rehearsal of the GPU algorithm.

This local control never touches a test font. No Qwen tensors are published.
"""

from pathlib import Path
import argparse, hashlib, time
import numpy as np
from math8mlx import WEIGHTS, REV, MODEL_FILES
from mathdata import HERE, PROMPT

PREFIX = HERE.parent / "prefix8"


def save(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez(out, revision=REV, **data)
    tmp.replace(path)


def export(enc):
    mx = enc.mx

    def matrix(m):
        if hasattr(m, "projection"):
            m = m.projection
        w = m.weight
        if hasattr(m, "bits"):
            assert m.bits == 4 and m.group_size == 64
            w = mx.dequantize(w, m.scales, m.biases, group_size=m.group_size, bits=m.bits, mode=m.mode)
        return np.asarray(w.astype(mx.float16))

    for i in (33, 34, 35):
        dest = PREFIX / f"layer-{i}.npz"
        if dest.exists():
            continue
        block = enc.model.layers[i]
        vals = {}
        for group, keys in [
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ]:
            for key in keys:
                vals[f"{group}.{key}.weight"] = matrix(getattr(getattr(block, group), key))
        for key in ("input_layernorm", "post_attention_layernorm"):
            vals[key + ".weight"] = matrix(getattr(block, key))
        save(dest, **vals)
        print(dest.name, sum(v.size for v in vals.values()), flush=True)
        del vals
    save(PREFIX / "final.npz", norm=matrix(enc.lm.norm), indices=np.asarray(enc.indices))


def extract(enc, part, limit):
    from encode import sheet
    import mlx.core as mx

    if part not in ("train", "dev"):
        raise ValueError(part)
    with np.load(HERE / f"{part}.npz") as f:
        ids = f["support"]
        inputs = f["images"][np.arange(len(ids))[:, None], ids]
    sha = hashlib.sha256(inputs.tobytes()).hexdigest()
    with np.load(HERE / f"8b4-{part}.npz") as d:
        assert d["revision"].item() == REV and d["support_sha"].item() == sha
    folder = PREFIX / part
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    for i, x in enumerate(inputs[:limit]):
        dest = folder / f"{i:04}.npz"
        key = hashlib.sha256((REV + PROMPT).encode() + x.tobytes()).hexdigest()
        if dest.exists():
            with np.load(dest) as data:
                if data["key"].item() != key:
                    raise ValueError("Stale sample")
            continue
        image = enc.processor(images=[sheet(x.astype("f") / 255.0)])
        features = enc.model.get_input_embeddings(
            enc.ids,
            pixel_values=mx.array(image["pixel_values"]),
            image_grid_thw=mx.array(image["image_grid_thw"], dtype=mx.int32),
        )
        position = features.position_ids
        if position is None:
            position = mx.tile(mx.arange(enc.ids.shape[1])[None, None], (3, 1, 1))
        h = enc.lm(
            enc.ids,
            inputs_embeds=features.inputs_embeds,
            mask=None,
            position_ids=features.position_ids,
            visual_pos_masks=features.visual_pos_masks,
            deepstack_visual_embeds=features.deepstack_visual_embeds,
            stop_after_layer=33,
            apply_final_norm=False,
        )
        mx.eval(h, position)
        pre = np.asarray(h[0].astype(mx.float16))
        if not np.isfinite(pre).all() or pre.shape[1] != 4096:
            raise ValueError("Invalid prefix")
        save(dest, key=key, prefix=pre, position=np.asarray(position), support_sha=sha)
        if i == 0 or (i + 1) % 40 == 0 or i + 1 == len(inputs):
            print(
                part,
                i + 1,
                len(inputs),
                pre.shape,
                position.shape,
                round(time.monotonic() - started, 1),
                "s",
                round(mx.get_peak_memory() / 2**20),
                "MiB",
                flush=True,
            )


def main():
    from encode import Encoder

    p = argparse.ArgumentParser()
    p.add_argument("--dev-only", action="store_true")
    args = p.parse_args()
    PREFIX.mkdir(exist_ok=True, parents=True)
    for name, digest in MODEL_FILES.items():
        with (WEIGHTS / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(name)
    print("Verified local MLX weights", flush=True)
    enc = Encoder(PROMPT, weights=WEIGHTS, vision_depth=27)
    export(enc)
    extract(enc, "dev", None)
    if not args.dev_only:
        extract(enc, "train", None)


if __name__ == "__main__":
    main()
