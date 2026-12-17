#!/bin/bash
# One-time setup. From this folder in Terminal:   bash setup.sh
# Safe to re-run. Everything it creates stays inside this folder.
set -eo pipefail
cd "$(dirname "$0")"
source ./activate.sh

step() { printf '\n==> %s\n' "$1"; }

step "1/6  uv (Python package manager)"
if command -v uv >/dev/null 2>&1; then
  echo "Using uv at $(command -v uv)"
else
  mkdir -p .tools/bin
  curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz \
    | tar -xz -C .tools/bin --strip-components=1
  echo "Installed uv into .tools/bin"
fi
uv --version

step "2/6  Python 3.12 and packages (PyTorch, transformers, ...)"
uv sync

step "3/6  Checking the Mac GPU (MPS)"
uv run python -c "import torch; ok = torch.backends.mps.is_available(); print('torch', torch.__version__, '| MPS available:', ok); raise SystemExit(0 if ok else 1)"

step "4/6  Downloading Paper 1 models (about 5 GB, first run only)"
uv run python download_models.py paper1

step "5/6  Preparing Paper 1 prompts from WikiText"
uv run python 01-nucleus-sampling/make_prompts.py

step "6/6  Smoke test"
uv run python smoke_test.py

if [ ! -d .git ]; then
  git init -q -b main && echo "Initialized a local git repo (nothing committed or pushed)"
fi

echo
echo "Setup complete. Each new Terminal window:"
echo "    cd \"$PWD\" && source activate.sh"
