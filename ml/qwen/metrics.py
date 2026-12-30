"""Independent image/recognition diagnostics for each round, no learning here."""

import csv
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from episodes import session
from fetch import ROOT, FONTS

ASSETS = ROOT / ".local/assets"


def distances(images, targets):
    def reduce(a):
        return a.reshape(-1, 12, 4, 12, 4).mean((2, 4))

    def blur(a):
        return np.stack([cv2.GaussianBlur(x, (9, 9), 1.5) for x in a])

    a, b = blur(images), blur(targets)
    ssim = (
        (2 * a * b + 0.0001)
        * (2 * (blur(images * targets) - a * b) + 0.0009)
        / (
            (a * a + b * b + 0.0001)
            * (blur(images * images) + blur(targets * targets) - a * a - b * b + 0.0009)
        )
    )
    coords = []
    for pred, true in zip(images > 0.36, targets > 0.36):
        if not pred.any() or not true.any():
            coords.append(48.0)
            continue

        def one_way(x, y):
            return cv2.distanceTransform((~y).astype("uint8"), cv2.DIST_L2, 5)[x].mean()

        coords.append(0.5 * (one_way(pred, true) + one_way(true, pred)))
    return {
        "density": np.abs(reduce(images) - reduce(targets)).mean((1, 2)),
        "ink": np.abs((images - targets).mean((1, 2))),
        "ssim": ssim[:, 4:-4, 4:-4].mean((1, 2)),
        "chamfer": np.asarray(coords),
    }


class Evaluator:
    def __init__(self, labels, targets):
        self.labels = list("".join(labels))
        self.targets = targets.reshape(-1, 48, 48)
        if len(self.labels) != len(self.targets):
            raise ValueError("Misaligned evaluation")
        self.dictionary = json.loads((ASSETS / "ready/dict.json").read_text())
        self.ocr = session(ASSETS / "inference.onnx")
        self.dino = session(ASSETS / "dino.onnx")
        self.target_features = self.visual(self.targets)

    def recognize(self, imgs):
        predictions = []
        for i in range(0, len(imgs), 32):
            t = np.repeat(1 - 2 * imgs[i : i + 32, None], 3, axis=1).astype("f")
            output = self.ocr.run(None, {"x": t})[0].argmax(2)
            for line in output:
                predictions.append(
                    "".join(
                        self.dictionary[k]
                        for j, k in enumerate(line)
                        if k and (j == 0 or k != line[j - 1])
                    )
                )
        return predictions

    def visual(self, imgs):
        # Identical content within each pair of sheets. DINO is a general
        # vision proxy, not a writer-ID or calibrated similarity model.
        blocks = imgs.reshape(-1, 4, 4, 48, 48).transpose(0, 1, 3, 2, 4).reshape(-1, 192, 192)
        pixels = np.stack([cv2.resize(1 - x, (224, 224), interpolation=cv2.INTER_CUBIC) for x in blocks])
        pixels = pixels[:, None] - np.array([0.485, 0.456, 0.406])[None, :, None, None]
        pixels /= np.array([0.229, 0.224, 0.225])[None, :, None, None]
        vectors = np.concatenate(
            [
                self.dino.run(None, {"pixel_values": pixels[i : i + 3].astype("f")})[0]
                for i in range(0, len(pixels), 3)
            ]
        )
        return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)

    def evaluate(self, images):
        images = np.asarray(images, dtype="f").reshape(-1, 48, 48)
        if not np.all(np.isfinite(images)) or images.shape != self.targets.shape:
            raise ValueError("Invalid predictions")
        values = distances(images, self.targets)
        predictions = self.recognize(images)
        values["ocr"] = (np.array(predictions) == np.array(self.labels)).astype(float)
        similarity = (self.visual(images) * self.target_features).sum(-1)
        values["dino"] = np.repeat(0.4 * similarity[:, 0] + 0.6 * similarity[:, 1:].mean(1), 16)
        return values, predictions


def aggregate(values, sl=slice(None)):
    return {key: float(array[sl].mean()) for key, array in values.items()}


def summarize(values, names):
    labels = np.repeat(names, len(values["density"]) // len(names))
    return dict(
        total=aggregate(values),
        faces={str(n): aggregate(values, labels == n) for n in np.unique(labels)},
    )


def save_csv(path, labels, names, values, predictions):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(["face", "query", "recognized", *values.keys()])
        for i, ch in enumerate(labels):
            w.writerow(
                [
                    names[i * len(names) // len(labels)],
                    ch,
                    predictions[i],
                    *[round(float(v[i]), 7) for v in values.values()],
                ]
            )


def grid(path, episodes, groups, title):
    # Fixed positions in the original order, never selected by performance.
    count = 12
    groups = [("参考字", episodes.supports[:, :count])] + list(groups)
    names = list(dict.fromkeys(episodes.names))
    height = len(groups) * 64 + 42
    page = Image.new("RGB", (134 + count * 66, 70 + len(names) * height), "#f7f6f1")
    draw = ImageDraw.Draw(page)

    def font(n):
        return ImageFont.truetype(str(FONTS / "wen.ttf"), n)

    draw.text((24, 16), title, fill="#182c38", font=font(27))
    for i, name in enumerate(names):
        top = 61 + i * height
        row = list(episodes.names).index(name)
        draw.text(
            (24, top), str(name) + "  /  " + str(episodes.bases[row]), font=font(21), fill="#007769"
        )
        for j, (caption, images) in enumerate(groups):
            y = top + 32 + 64 * j
            draw.text((24, y + 18), caption, fill="#182c38", font=font(19))
            for k, image in enumerate(images.reshape(len(episodes), -1, 48, 48)[row, :count]):
                tile = Image.fromarray(np.uint8(255 * (1 - np.clip(image, 0, 1)))).resize(
                    (62, 62), Image.Resampling.LANCZOS
                )
                page.paste(tile, (117 + 66 * k, y))
    page.save(path)
