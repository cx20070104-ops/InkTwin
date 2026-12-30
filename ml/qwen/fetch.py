"""Download only public, fixed-revision model and font assets, under .local/."""

import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local/qwen"
FONTS = ROOT / ".local/fonts"
WEIGHTS = WORK / "weights"
REV = "2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b"
HUB = f"https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit/resolve/{REV}/"
RAW = "https://raw.githubusercontent.com/"
GOOGLE = RAW + "google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/"
NANI = RAW + "max32002/nanifont/90df131fa7c30363f4ab8be5af450d06c128ca49/"
EXTRA = {
    "long": "LongCang",
    "mao": "LiuJianMaoCao",
    "zhi": "ZhiMangXing",
    "ma": "MaShanZheng",
    "cool": "ZCOOLKuaiLe",
}
SHA = {
    "model.safetensors": "90eeb02604181dbcccd0a30a1f550a4a8928ca7dcbee4aee1449239306cfdfca",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def fetch(job):
    path, url = job
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    if not path.is_file():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "4",
                "--connect-timeout",
                "25",
                "--max-time",
                "3600",
                "-C",
                "-",
                "-o",
                str(temp),
                url,
            ],
            check=True,
        )
    src = path if path.is_file() else temp
    with src.open("rb") as f:
        if path.suffix == ".ttf" and f.read(4) not in (b"\x00\x01\x00\x00", b"OTTO"):
            raise ValueError(f"Invalid font {src}")
        if path.name in SHA and hashlib.file_digest(f, "sha256").hexdigest() != SHA[path.name]:
            raise ValueError(f"Checksum mismatch for {src}")
    if src != path:
        src.replace(path)
    print(path.name, path.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonts-only", action="store_true")
    args = parser.parse_args()
    jobs = [
        (FONTS / "nani.ttf", NANI + "ttf/NaniFont-Regular.ttf"),
        (FONTS / "nani-OFL.txt", NANI + "SIL_Open_Font_License_1.1.txt"),
    ]
    for name, family in EXTRA.items():
        url = GOOGLE + family.lower() + "/"
        jobs.extend(
            [
                (FONTS / f"{name}.ttf", url + family + "-Regular.ttf"),
                (FONTS / f"{name}-OFL.txt", url + "OFL.txt"),
            ]
        )
    if not args.fonts_only:
        jobs.extend(
            (WEIGHTS / name, HUB + name)
            for name in [
                *SHA,
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
                "generation_config.json",
            ]
        )
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))


if __name__ == "__main__":
    main()
