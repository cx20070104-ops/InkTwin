"""Export, reload and validate actual MLX LoRA projections on full Qwen3-VL."""

import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
from fetch import REV, WORK
from encode import Encoder

PACKAGE = Path(__file__).resolve().parent / "weights"
PREFIX = "language_model.model.layers.35."
PROJECTIONS = {"attention_lora": "self_attn.o_proj", "down_lora": "mlp.down_proj"}


def export(run, dest):
    import torch
    from episodes import Episodes
    from evaluate import load_teacher

    torch.set_num_threads(3)
    teacher = load_teacher(run)
    dest.mkdir(exist_ok=True, parents=True)
    weights = {k: v.detach().numpy() for k, v in teacher.state_dict().items()}
    adapters = {}
    for key, suffix in PROJECTIONS.items():
        for side in ("A", "B"):
            # MLX uses input @ A @ B, PyTorch uses two F.linear operations.
            adapters[PREFIX + suffix + "." + side] = weights.pop("qwen." + key + "." + side).T.copy()
    save_file(
        adapters,
        str(dest / "adapter.safetensors"),
        metadata={"revision": REV, "rank": "8", "alpha": "16"},
    )
    save_file(weights, str(dest / "head.safetensors"), metadata={"run": run})
    spec = dict(
        base="mlx-community/Qwen3-VL-4B-Instruct-4bit",
        revision=REV,
        rank=8,
        alpha=16,
        run=run,
        local=teacher.decoder.adjust is not None,
        projections=list(PROJECTIONS.values()),
        layer=35,
        adapter_parameters=sum(v.size for v in adapters.values()),
        trainable_parameters=sum(v.numel() for v in teacher.parameters()),
    )
    (dest / "config.json").write_text(json.dumps(spec, indent=2) + chr(10))
    dev = Episodes("dev", "cpu")
    with torch.no_grad():
        batch = dev.fixed()
        full = teacher(batch)[2]
        off = teacher(batch, "frozen")[2]
    np.savez(WORK / (run + "-parity.npz"), ref=dev.supports, full=full.numpy(), off=off.numpy())
    print(spec, flush=True)


class Native:
    def __init__(self, dest=PACKAGE, prepare_tuning=False):
        from mlx_vlm.trainer.peft.lora import LoRaLayer

        config = json.loads((dest / "config.json").read_text())
        if config["revision"] != REV or config["layer"] != 35:
            raise ValueError("Incompatible InkTwin adapter")
        self.encoder = enc = Encoder()
        if prepare_tuning and not (WORK / "frozen-tail.npz").is_file():
            enc.export_tail()
        adapter = load_file(str(dest / "adapter.safetensors"))
        self.head = load_file(str(dest / "head.safetensors"))
        self.layers = []
        for parent, key, name in [
            (enc.layer.self_attn.o_proj, "projection", "self_attn.o_proj"),
            (enc.layer.mlp, "down_proj", "mlp.down_proj"),
        ]:
            lora = LoRaLayer(getattr(parent, key), rank=config["rank"], alpha=config["alpha"])
            for side in ("A", "B"):
                v = adapter[PREFIX + name + "." + side]
                if v.shape != getattr(lora, side).shape:
                    raise ValueError("LoRA matrix shape mismatch")
                setattr(lora, side, enc.mx.array(v))
            setattr(parent, key, lora)
            lora.eval()
            self.layers.append(lora)
        self.scale = config["alpha"] / config["rank"]

    def tune(self, raw):
        from personal import personalize

        for lora in self.layers:
            lora.scale = self.scale
        return personalize(self.encoder, raw)

    def style(self, support, enabled=True):
        for lora in self.layers:
            lora.scale = self.scale if enabled else 0.0
        h = self.encoder(support)[2].astype("f")
        pooled = 0.8 * h[:-1].mean(0) + 0.2 * h[-1]
        normalized = ((pooled - self.head["center"]) / self.head["spread"]).clip(-4.0, 4.0) * 0.45
        vector = np.tanh(self.head["readout.0.weight"] @ normalized + self.head["readout.0.bias"])
        if not np.isfinite(vector).all():
            raise ValueError("Invalid output")
        return vector


def verify(dest):
    run = json.loads((dest / "config.json").read_text())["run"]
    native = Native(dest)
    inputs = np.load(WORK / (run + "-parity.npz"))
    report = {}
    outputs = []
    for k in ("full", "off"):
        z = np.stack([native.style(y, k == "full") for y in inputs["ref"]])
        outputs.append(z)
        expected = inputs[k]
        similarity = (z * expected).sum(1) / (
            np.linalg.norm(z, axis=1) * np.linalg.norm(expected, axis=1)
        )
        report[k] = dict(
            cosine=float(similarity.mean()),
            min_cosine=float(similarity.min()),
            mae=float(np.abs(z - expected).mean()),
        )
    report["adapter_delta"] = float(np.abs(outputs[0] - outputs[1]).mean())
    print(json.dumps(report, indent=2), flush=True)
    if min(report[k]["min_cosine"] for k in ("full", "off")) < 0.995 or report["adapter_delta"] <= 1e-5:
        raise ValueError("Native LoRA verification failed")
    (dest / "parity.json").write_text(json.dumps(report, indent=2) + chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", metavar="RUN")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dest", type=Path, default=PACKAGE)
    args = parser.parse_args()
    if args.export:
        export(args.export, args.dest)
    if args.verify:
        verify(args.dest)
