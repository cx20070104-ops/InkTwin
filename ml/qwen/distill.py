"""Fit a browser encoder to Qwen style vectors. The spatial decoder is shared."""

import json
import torch
from torch import nn
from torch.nn import functional as F
from fetch import WORK
from network import Decoder, stack


class Student(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.encode = stack([360, 96, 64])
        self.combine = stack([117, 96, 48])
        self.decoder = Decoder(local=local)
        self.decoder.requires_grad_(False)

    def embed(self, pairs, confidence, code, base, weight):
        weights = (confidence / confidence.sum(1, keepdim=True)).unsqueeze(2)
        pooled = (self.encode(pairs) * weights).sum(1)
        return self.combine(torch.cat([pooled, code, base, weight[:, None]], 1))

    def predict(self, z, data):
        return self.decoder(z, data["code"], data["base"], data["weight"], data["query"], data["prior"])

    def forward(self, data):
        z = self.embed(data["pair"], data["confidence"], data["code"], data["base"], data["weight"])
        flow, pen = self.predict(z, data)
        return flow, pen, z

    def distillation_loss(self, batch, flow, z):
        target = batch["teacher_style"]
        with torch.no_grad():
            target_flow, _ = self.predict(target, batch)
        return (
            0.32 * F.mse_loss(z, target)
            + 0.09 * (1 - F.cosine_similarity(z, target).mean())
            + 0.4 * F.smooth_l1_loss(flow, target_flow)
        )


@torch.no_grad()
def from_teacher(teacher, training, validation):
    for dataset in (training, validation):
        cache = dataset.shared
        styles = [
            teacher.embed(r, a)
            for r, a in zip(cache["residual"].split(12), cache["attention"].split(12))
        ]
        cache["teacher_style"] = torch.cat(styles)
        for key in ("residual", "attention", "reference"):
            del cache[key]
    student = Student(teacher.decoder.adjust is not None)
    student.decoder.load_state_dict(teacher.decoder.state_dict())
    return student.to(training.device)


def load_student(run, device="cpu"):
    from fit import restore

    folder = WORK / "runs" / run
    args = json.loads((folder / "args.json").read_text())
    if not args["distill"]:
        raise ValueError("A trained student run is required")
    model = Student(args["local"])
    source = folder / json.loads((folder / "best.json").read_text())["path"]
    if not restore(source, model):
        raise ValueError("No accepted student")
    return model.eval().to(device)
