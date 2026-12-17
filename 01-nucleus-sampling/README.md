# Paper 1: The Curious Case of Neural Text Degeneration

Holtzman et al., 2019 (ICLR 2020). [arXiv 1904.09751](https://arxiv.org/abs/1904.09751)

## Results

Model: GPT-2 Large, 100 WikiText-2 prompts, 50 new tokens each.

| Method | Repetition rate | Distinct-2 |
|---|---|---|
| Greedy | | |
| Beam search | | |
| Pure sampling (T=1.0) | | |
| Top-k (k=40) | | |
| Top-p (p=0.95) | | |

What matches the paper:

What didn't, and why:

## Run it

```bash
source activate.sh
python 01-nucleus-sampling/decoding.py
```

## Files

| File | What it is |
|---|---|
| `decoding.py` | My generate loop and the four picking rules, written from scratch |
| `metrics.py` | Repetition rate and distinct-n |
| `make_prompts.py` | Builds `data/prompts.json` (already run by `setup.sh`) |
| `results/` | Generated text and tables |
