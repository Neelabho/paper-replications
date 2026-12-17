"""Download model weights into this project's .cache/huggingface folder.

Usage:  python download_models.py paper1     (default)
        python download_models.py all
"""
import sys

from huggingface_hub import snapshot_download

MODELS = {
    "paper1": ["openai-community/gpt2-large", "Qwen/Qwen3-0.6B"],
    "paper2": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"],
    "paper5": ["Qwen/Qwen3-1.7B"],
}
WEIGHTS_ONLY = ["*.json", "*.safetensors", "*.txt", "*.model"]

which = sys.argv[1] if len(sys.argv) > 1 else "paper1"
names = sorted({m for ms in MODELS.values() for m in ms}) if which == "all" else MODELS[which]

for name in names:
    print("downloading", name)
    print("  ->", snapshot_download(name, allow_patterns=WEIGHTS_ONLY))
