"""Local-only workbench. Never expose training data or write user glyphs to disk."""

import argparse
import json
import os
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, unquote

import numpy as np
from fetch import ROOT

WEB = (ROOT / "dist").resolve()
SIZE = 16 * 48 * 48
MAX_TUNE_SIZE = 200 + (16 + 2 * (32 + 12)) * 48 * 48


class Workbench(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".woff2": "font/woff2",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, *_):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def reply(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    @property
    def local_host(self):
        return f"127.0.0.1:{self.server.server_port}"

    def send_head(self):
        if self.headers.get("Host") != self.local_host:
            self.send_error(403)
            return
        path = unquote(urlsplit(self.path).path)
        if path in ("/", "/index.html"):
            self.reply(self.server.home, "text/html; charset=utf-8")
            return
        file = Path(self.translate_path(self.path)).resolve()
        if (
            not file.is_relative_to(WEB)
            or not file.is_file()
            or any(p.startswith(".") for p in path.split("/"))
        ):
            self.send_error(404)
            return
        return super().send_head()

    def do_POST(self):
        if self.path not in ("/qwen/style", "/qwen/tune"):
            self.send_error(404)
            return
        if (
            self.headers.get("Host") != self.local_host
            or self.headers.get("Origin") != "http://" + self.local_host
        ):
            self.send_error(403)
            return
        size = self.headers.get("Content-Length", "")
        if (
            self.headers.get("Content-Type") != "application/octet-stream"
            or not size.isascii()
            or not size.isdecimal()
            or len(size) > 6
            or (
                int(size) != SIZE
                if self.path == "/qwen/style"
                else not SIZE < int(size) <= MAX_TUNE_SIZE
            )
        ):
            self.send_error(400)
            return
        raw = self.rfile.read(int(size))
        if len(raw) != int(size):
            self.send_error(400)
            return
        try:
            if self.path == "/qwen/style":
                samples = np.frombuffer(raw, dtype=np.uint8).reshape(16, 48, 48).astype("f") / 255
                response = (
                    self.server.executor.submit(self.server.model.style, samples).result().tolist()
                )
            else:
                response = self.server.executor.submit(self.server.model.tune, raw).result()
            body = json.dumps(response, allow_nan=False).encode()
        except ValueError:
            self.send_error(422)
            return
        except Exception as error:
            print("本机推理失败", type(error).__name__, flush=True)
            self.send_error(503)
            return
        self.reply(body, "application/json")


def serve(port, launch=True):
    if not (WEB / "refine-v1.bin").is_file():
        raise SystemExit("请先构建工作台 npm run build")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from native import Native

    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        ThreadingHTTPServer(("127.0.0.1", port), Workbench) as server,
    ):
        server.executor = pool
        print("正在读取移动硬盘上的 Qwen3-VL-4B 和 LoRA 权重，首次启动可能需要数分钟。", flush=True)
        server.model = pool.submit(Native, prepare_tuning=True).result()
        server.home = (
            (WEB / "index.html")
            .read_bytes()
            .replace(b"</head>", b'<meta name="inktwin-qwen" content="native"></head>')
        )
        address = f"http://127.0.0.1:{server.server_port}/"
        print("InkTwin 本机增强已就绪", address, flush=True)
        print("16 个不同汉字可用本机增强，32 个可用个人微调。按 Control + C 结束。", flush=True)
        if launch:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18129)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    serve(args.port, not args.no_open)
