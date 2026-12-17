"""Checks that Paper 1 will run: Mac GPU works, both models load, logits come out."""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)
if device != "mps":
    print("WARNING: running on CPU. Paper 1 will still work, just slowly.")

for name, dtype in [("Qwen/Qwen3-0.6B", torch.float16), ("openai-community/gpt2-large", torch.float32)]:
    start = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()

    ids = tok("The capital of France is", return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]   # scores for the next token
    probs = logits.float().softmax(-1)
    top = torch.topk(probs, 5)

    print(f"\n{name}  (load + 1 forward pass: {time.time() - start:.1f}s)")
    for p, i in zip(top.values, top.indices):
        print(f"  {tok.decode(i)!r:>12}  {p.item():.3f}")

    del model
    if device == "mps":
        torch.mps.empty_cache()

print("\nSmoke test passed.")
