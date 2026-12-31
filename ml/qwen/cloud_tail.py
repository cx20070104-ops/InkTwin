"""Real Qwen3-VL block replay. Only low-rank deltas and the symbol head are saved."""

import hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from mathdata import PROMPT
from mathnet import SymbolNet, REVISIONS
from mathscore import sha
from network import LowRank

MANIFEST = Path(__file__).with_name("openi-model.json")
PROJECTORS = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")


def mounted(root, deadline):
    spec = json.loads(MANIFEST.read_text())
    assert spec["revision"] == REVISIONS["8b"]
    roots = [f.parent for f in root.rglob("model.safetensors.index.json")]
    if len(roots) != 1:
        raise ValueError(f"Expected one mounted Qwen3-VL model, found {len(roots)}")
    base = roots[0]
    for name, entry in spec["files"].items():
        path = base / name
        if time.monotonic() > deadline:
            raise TimeoutError("Mounted model validation timed out")
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise ValueError(f"Unexpected mounted file {name}")
        print("verified", name, entry["bytes"], flush=True)
    return base


def tokens(vocab):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(vocab))
    pre = tok.encode("<|im_start|>user\n" + PROMPT + "<|vision_start|>").ids
    post = tok.encode("<|vision_end|><|im_end|>\n").ids
    if pre[-1] != 151652 or post[0] != 151653:
        raise ValueError("Unexpected multimodal special tokens")
    return pre + [151655] * 64 + post, [
        len(pre) + y * 8 + x for y in range(1, 8, 2) for x in range(1, 8, 2)
    ] + [len(pre) + 64]


def pixels(refs):
    if refs.ndim != 4 or refs.shape[1:] != (16, 48, 48) or refs.dtype != np.uint8:
        raise ValueError("Unexpected reference sheet")
    sheets = 255 - refs.reshape(-1, 4, 4, 48, 48).transpose(0, 1, 3, 2, 4).reshape(-1, 192, 192)
    samples = np.stack(
        [np.asarray(Image.fromarray(s).resize((256, 256), Image.Resampling.LANCZOS)) for s in sheets]
    )
    # Same 2x2 spatial merge and two identical temporal patches as the MLX processor.
    x = samples.astype("f") * (1 / 255.0) * 2.0 - 1.0
    x = np.broadcast_to(x[:, None, None, :, :], (len(x), 2, 3, 256, 256)).reshape(
        -1, 2, 3, 8, 2, 16, 8, 2, 16
    )
    return torch.from_numpy(x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(-1, 1536).copy())


class Capture:
    """For fixed-length sheets the causal mask and RoPE phases are shared."""

    def __init__(self, model, sequence, depth=3):
        self.model = model
        self.blocks = tuple(model.language_model.layers[-depth:])
        self.norm = model.language_model.norm
        self.device = self.norm.weight.device
        self.dtype = self.norm.weight.dtype
        self.ids, self.indices = (
            torch.tensor(x, device=self.device, dtype=torch.long) for x in sequence
        )
        self.positions = None
        self.values = {}
        self.handles = []
        if not model.config.text_config.rms_norm_eps == 1e-6:
            raise ValueError("Unexpected norm epsilon")

        def before(module, args, kw):
            self.values["prefix"] = args[0].detach()
            mask = kw.get("attention_mask")
            if mask is not None:
                expected = torch.ones_like(mask, dtype=torch.bool).tril()
                actual = mask if mask.dtype == torch.bool else mask == 0
                if not torch.equal(actual, expected):
                    raise ValueError("A sheet was split into packed sequences")
            pair = kw["position_embeddings"]
            if self.positions is None:
                self.positions = tuple(v[:1].detach().clone() for v in pair)
            for x, y in zip(pair, self.positions):
                if not torch.equal(x, y.expand_as(x)):
                    raise ValueError("Images do not share exact position phases")

        self.handles.append(self.blocks[0].register_forward_pre_hook(before, with_kwargs=True))

        def item(name):
            def tap(module, args):
                self.values[name] = args[0].index_select(1, self.indices).detach()

            return tap

        self.handles.append(self.blocks[-1].input_layernorm.register_forward_pre_hook(item("residual")))
        self.handles.append(
            self.blocks[-1].self_attn.o_proj.register_forward_pre_hook(item("attention"))
        )

    @torch.no_grad()
    def batch(self, refs):
        self.values = {}
        n = len(refs)
        grid = torch.tensor([[1, 16, 16]], device=self.device).repeat(n, 1)
        ids = self.ids[None].repeat(n, 1)
        # Repeated temporal positions belong to the same image. Supply an explicit
        # all-valid mask so Transformers does not infer multiple packed sequences.
        h = self.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            image_grid_thw=grid,
            pixel_values=pixels(refs).to(self.device, self.dtype),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        self.values["reference"] = h.index_select(1, self.indices)
        if set(self.values) != {"reference", "prefix", "residual", "attention"}:
            raise ValueError("Missing hidden states")
        return dict(self.values)

    @torch.no_grad()
    def features(self, d, deadline, batch=12):
        refs = (d.support_images * 255.0).round().byte().reshape(-1, 16, 48, 48).cpu().numpy()
        if hashlib.sha256(refs.tobytes()).hexdigest() != d.support_sha():
            raise ValueError("Support changed")
        parts = []
        for i in range(0, len(refs), batch):
            if time.monotonic() > deadline:
                raise TimeoutError("Reference encoding timed out")
            parts.append(self.batch(refs[i : i + batch]))
            if i % (batch * 10) == 0:
                print("encode", d.part, i + len(parts[-1]["prefix"]), len(refs), flush=True)
        for key in parts[0]:
            value = torch.cat([v[key] for v in parts])
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite model activation")
            setattr(d, key, value if key == "prefix" else value.float())

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.values.clear()
        self.model = None

    def tail(self):
        return Replay(self.blocks, self.norm, self.positions, self.indices)


class Replay(nn.Module):
    """Execute the actual frozen last blocks with live LoRA on Q, V, O and down."""

    def __init__(self, blocks, norm, positions, indices):
        super().__init__()
        # These modules are borrowed, already on the target device, never serialized.
        self.layers = tuple(blocks)
        self.final = (norm,)
        self.width = norm.weight.numel()
        self.positions = positions
        self.indices = indices
        self.revision = REVISIONS["8b"] + f"/last-{len(blocks)}-q-v-o-down-r8"
        self.projections = tuple(block.get_submodule(name) for block in blocks for name in PROJECTORS)
        if any(p.requires_grad for b in blocks for p in b.parameters()):
            raise ValueError("Base must be frozen")
        self.adapt = nn.ModuleList([LowRank(m.in_features, m.out_features, 8) for m in self.projections])
        self.expected_gradients = len(self.projections) * 2

    def forward(self, prefix, placeholder, enabled=True):
        batch = prefix.shape[0]
        pos = tuple(x.expand(batch, -1, -1) for x in self.positions)

        def addition(adapter):
            def hook(module, inp, y):
                return y + adapter(inp[0].float()).to(y.dtype)

            return hook

        hooks = []
        try:
            if enabled:
                for m, d in zip(self.projections, self.adapt):
                    hooks.append(m.register_forward_hook(addition(d)))
            h = prefix
            for layer in self.layers:
                # No padding in a batch. PyTorch SDPA uses the same causal mask as the full forward.
                h = layer(h, position_embeddings=pos, attention_mask=None, use_cache=False)
            return self.final[0](h.index_select(1, self.indices)).float()
        finally:
            for h in hooks:
                h.remove()


def builder(cache):
    def build(kind, model):
        if kind not in ("joint", "frozen", "vision") or model != "8b":
            raise ValueError("Wrong model")
        return SymbolNet(kind, model, cache.tail())

    return build


def miniature(device="cpu", dtype=torch.float32):
    """Random-size unit fixture, never used for reported training quality."""
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(
        text_config=dict(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            num_hidden_layers=5,
            vocab_size=200,
            rms_norm_eps=1e-6,
            rope_theta=5000000,
            rope_scaling=dict(rope_type="default", mrope_section=[4, 2, 2], mrope_interleaved=True),
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            out_hidden_size=64,
            num_heads=4,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=256,
            deepstack_visual_indexes=[0, 1],
        ),
        image_token_id=152,
        video_token_id=153,
        vision_start_token_id=150,
        vision_end_token_id=151,
    )
    config._attn_implementation = "sdpa"
    model = (
        Qwen3VLForConditionalGeneration(config)
        .model.to(device=device, dtype=dtype)
        .eval()
        .requires_grad_(False)
    )
    seq = [1, 11, 150] + [152] * 64 + [151, 2, 8]
    ids = [3 + 8 * y + x for y in range(1, 8, 2) for x in range(1, 8, 2)] + [67]
    return Capture(model, (seq, ids))


def check():
    torch.manual_seed(1918)
    torch.set_num_threads(3)
    for dt in [torch.float32, torch.bfloat16]:
        cap = miniature(dtype=dt)
        rows = cap.batch(np.random.default_rng(524).integers(0, 256, (4, 16, 48, 48), dtype="uint8"))
        cap.close()
        tail = cap.tail()
        h = tail(rows["prefix"], None)
        c = float(F.cosine_similarity(h.detach(), rows["reference"].float(), dim=-1).mean())
        if c < 0.999:
            raise ValueError(f"Cached block replay disagrees with full forward: {c}")
        target = torch.randn_like(h)
        opt = torch.optim.AdamW(tail.parameters(), lr=0.002)
        for _ in range(4):
            opt.zero_grad()
            loss = F.mse_loss(tail(rows["prefix"], None), target)
            loss.backward()
            opt.step()
        gradients = [p.grad.norm().item() for p in tail.parameters()]
        assert len(gradients) == 24 and all(np.isfinite(x) and x > 0 for x in gradients)
        assert torch.equal(tail(rows["prefix"], None, False), h.detach())
        assert not torch.equal(tail(rows["prefix"], None, True), h.detach())
        print(
            "Miniature fixture",
            dt,
            "replay",
            c,
            "nonzero gradients",
            len(gradients),
            "min",
            min(gradients),
        )


if __name__ == "__main__":
    check()
