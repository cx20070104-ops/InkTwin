#!/bin/zsh
# Optional loopback-only Qwen workbench on Apple Silicon.
set -eu
cd "$(dirname "$0")/.."
export ROOT="$PWD" TMPDIR="$PWD/.local/tmp/" XDG_CACHE_HOME="$PWD/.local/cache"
export TORCH_HOME="$PWD/.local/cache/torch" HF_HOME="$PWD/.local/cache/hf"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
if [[ -f .local/env ]]; then
  source .local/env
elif [[ -x .local/venv/bin/python ]]; then
  PY="$PWD/.local/venv/bin/python"
else
  PY="${PY:-python3}"
fi
if [[ ! -f .local/qwen/weights/model.safetensors || ! -f ml/qwen/weights/adapter.safetensors ]]; then
  echo '未找到本机权重，请按 ml/qwen/README.md 恢复模型文件。'
  exit 1
fi
exec "$PY" -u ml/qwen/serve.py "$@"
