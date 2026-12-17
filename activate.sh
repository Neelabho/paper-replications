# Run this in every new Terminal window, from this folder:
#     source activate.sh
# It keeps every download and cache inside this project folder
# and switches on the project's Python environment.

if [ -n "${ZSH_VERSION:-}" ]; then
  _here="${(%):-%x}"
else
  _here="${BASH_SOURCE[0]}"
fi
export PROJECT_ROOT="$(cd "$(dirname "$_here")" && pwd)"
unset _here

export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.cache/python"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export IPYTHONDIR="$PROJECT_ROOT/.cache/ipython"
export JUPYTER_CONFIG_DIR="$PROJECT_ROOT/.cache/jupyter/config"
export JUPYTER_DATA_DIR="$PROJECT_ROOT/.cache/jupyter/data"
export JUPYTER_RUNTIME_DIR="$PROJECT_ROOT/.cache/jupyter/runtime"
export PYTORCH_ENABLE_MPS_FALLBACK=1   # ops missing on the Mac GPU fall back to CPU instead of crashing
export PATH="$PROJECT_ROOT/.tools/bin:$PATH"

if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
  . "$PROJECT_ROOT/.venv/bin/activate"
fi
