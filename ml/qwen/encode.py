"""Run Qwen3-VL on support sheets. Cache the inputs to the first adapted layer."""

import argparse
import hashlib
import time
import numpy as np
from PIL import Image
from fetch import REV, WEIGHTS, WORK
from corpus import K, data, tasks, transform


def sheet(samples):
    if samples.shape != (K, 48, 48):
        raise ValueError("Expected 16 normalized glyphs")
    ink = samples.reshape(4, 4, 48, 48).transpose(0, 2, 1, 3).reshape(192, 192)
    return (
        Image.fromarray(np.rint(255 * (1 - np.clip(ink, 0, 1))).astype("uint8"))
        .resize((256, 256), Image.Resampling.LANCZOS)
        .convert("RGB")
    )


class Encoder:
    def __init__(self, prompt="观察这组汉字的笔画风格。", *, weights=WEIGHTS, vision_depth=24):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.utils import load_model
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor
        from tokenizers import Tokenizer

        mx.set_cache_limit(400 * 2**20)
        self.model = load_model(weights)
        self.model.eval()
        self.model.freeze()
        self.mx = mx
        self.processor = Qwen3VLImageProcessor(min_pixels=65536, max_pixels=65536)
        tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
        pre = tok.encode("<|im_start|>user" + chr(10) + prompt + "<|vision_start|>").ids
        post = tok.encode("<|vision_end|><|im_end|>" + chr(10)).ids
        assert pre[-1] == 151652 and post[0] == 151653
        self.ids = mx.array([pre + [151655] * 64 + post])
        # Last visual token in each 2x2 glyph block and the end-of-image token.
        self.indices = mx.array(
            [len(pre) + 8 * y + x for y in range(1, 8, 2) for x in range(1, 8, 2)] + [len(pre) + 64]
        )
        self.layer = self.model.layers[-1]
        assert len(self.model.layers) == 36 and len(self.model.vision_tower.blocks) == vision_depth
        self.lm = self.model.language_model.model
        self.output = self.layer.self_attn.o_proj
        captured = {}

        class Tap(nn.Module):
            def __init__(self, name, projection):
                super().__init__()
                self.name = name
                self.projection = projection

            def __call__(self, x):
                captured[self.name] = x
                return self.projection(x)

        self.captured = captured
        self.layer.input_layernorm = Tap("residual", self.layer.input_layernorm)
        self.layer.self_attn.o_proj = Tap("attention", self.output)

    def export_tail(self, *, destination=None, revision=None):
        """Dequantize just block 35's frozen tail for PyTorch/MPS autograd."""
        mx = self.mx
        mlp = self.layer.mlp

        def weight(module):
            assert module.bits == 4 and module.group_size == 64
            w = mx.dequantize(
                module.weight,
                module.scales,
                module.biases,
                group_size=module.group_size,
                bits=module.bits,
                mode=module.mode,
            )
            return np.asarray(w.astype(mx.float16))

        fields = dict(
            o_proj=weight(self.output),
            gate_proj=weight(mlp.gate_proj),
            up_proj=weight(mlp.up_proj),
            down_proj=weight(mlp.down_proj),
            post_norm=np.asarray(self.layer.post_attention_layernorm.weight.astype(mx.float32)),
            norm=np.asarray(self.lm.norm.weight.astype(mx.float32)),
        )
        print("Block 35:", {k: v.shape for k, v in fields.items()}, flush=True)
        if destination is None:
            if fields["o_proj"].shape[0] != 2560:
                raise ValueError("An alternate model requires its own tail path")
            destination = WORK / "frozen-tail.npz"
        if revision is not None:
            fields["revision"] = revision
        np.savez(destination, **fields)

    def __call__(self, support):
        mx = self.mx
        image = self.processor(images=[sheet(support)])
        assert image["image_grid_thw"].tolist() == [[1, 16, 16]]
        h = self.model.hidden_state_at_layer(
            self.ids,
            layer=36,
            pixel_values=mx.array(image["pixel_values"]),
            image_grid_thw=mx.array(image["image_grid_thw"], dtype=mx.int32),
        )
        values = [self.captured.pop("residual"), self.captured.pop("attention"), self.lm.norm(h)]
        values = [v[0, self.indices].astype(mx.float16) for v in values]
        mx.eval(*values)
        return tuple(np.asarray(v) for v in values)


def cache(split, encoder, count, paired):
    chars, tiles = data(split)
    plan = list(tasks(split, chars, count, paired))
    dest = WORK / f"features-{split}"
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    for i, (name, idx, _, p) in enumerate(plan):
        y = transform(tiles[name][idx], p)
        key = hashlib.sha256(REV.encode() + y.tobytes()).hexdigest()
        path = dest / f"{i:05}.npz"
        if path.exists():
            with np.load(path) as f:
                if f["key"].item() == key:
                    continue
        residual, attn, target = encoder(y)
        if not np.isfinite(target).all():
            raise ValueError(f"Non-finite hidden states in {name}")
        tmp = dest / f"{i:05}.tmp.npz"
        np.savez(tmp, key=key, residual=residual, attention=attn, reference=target)
        tmp.replace(path)
        if i == 0 or (i + 1) % 20 == 0 or i + 1 == len(plan):
            print(
                split,
                i + 1,
                "/",
                len(plan),
                name,
                round(time.monotonic() - start, 2),
                "s, peak MiB",
                round(encoder.mx.get_peak_memory() / 2**20),
                flush=True,
            )
            if not i:
                sheet(y).save(dest / "first.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev", "test", "fit"], default="fit")
    parser.add_argument("--sets", type=int, default=40)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    encoder = Encoder()
    if not (WORK / "frozen-tail.npz").exists():
        encoder.export_tail()
    for split in ("dev", "train") if args.split == "fit" else (args.split,):
        cache(split, encoder, args.sets, args.paired)


if __name__ == "__main__":
    main()
