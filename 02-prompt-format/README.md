# Paper 2: Prompt format sensitivity

Sclar et al., *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design* (ICLR 2024). [arXiv 2310.11324](https://arxiv.org/abs/2310.11324)

**Result: reproduced for the small model, partly for the larger one.** Changing only casing, separators and spacing moves Qwen3-0.6B's accuracy by 22 to 53 points, well beyond sampling noise. Qwen3-1.7B's spread (12 to 17 points) is about what noise alone would produce. The best format for one model is never the best for the other (rank correlations −0.42 to +0.23).

## Results

3 tasks × 24 formats × 200 examples × 2 models; 2-shot (SST-2, BoolQ) or 4-shot (AG News), scored by the log-probability of each label token.

| Task | Model | Min | Median | Max | Spread | Noise-only spread, 95th pct | Default format |
|---|---|---|---|---|---|---|---|
| SST-2 | Qwen3-0.6B | 61.0 | 82.7 | 89.5 | **28.5** | 14.5 | 84.5 |
| SST-2 | Qwen3-1.7B | 81.5 | 90.5 | 93.5 | **12.0** | 11.5 | 86.0 |
| BoolQ | Qwen3-0.6B | 43.5 | 57.0 | 65.5 | **22.0** | 18.0 | 60.5 |
| BoolQ | Qwen3-1.7B | 60.0 | 70.5 | 73.5 | **13.5** | 16.5 | 72.0 |
| AG News | Qwen3-0.6B | 23.5 | 64.0 | 76.5 | **53.0** | 18.0 | 67.0 |
| AG News | Qwen3-1.7B | 65.5 | 75.0 | 82.5 | **17.0** | 15.5 | 78.5 |

Paper: spreads up to 76 points (LLaMA-2-13B) and about 10 points on average across 50+ tasks and several models; format performance only weakly correlates between models.

![accuracy by format](results/accuracy_by_format.png)

**Noise-only spread** is the max − min expected if all 24 formats were equally good, each measured on 200 examples (20,000 binomial simulations). It treats formats as independent, which overstates the noise (all formats share the same examples), so it is a conservative bar.

| Task | Spearman ρ, format accuracies 0.6B vs 1.7B | Same best format? | 0.6B's best format, rank for 1.7B |
|---|---|---|---|
| SST-2 | −0.42 | no | 18 of 24 |
| BoolQ | −0.14 | no | 5 of 24 |
| AG News | +0.23 | no | 5 of 24 |

### What matches the paper

- Spreads of tens of points from formatting alone: 53 points on AG News for the 0.6B model, where one format scores 23.5% (below the 25% of guessing among 4 classes) and another 76.5%.
- Format rankings do not transfer between models: rank correlations near zero or negative, and the best format never coincides.
- The natural-looking default format is not the best format for any task or model.

### What didn't, and why

- **The 1.7B model's spread is within noise.** The paper reports large spreads even for LLaMA-2-70B. Our 1.7B checkpoint is instruction-tuned, which may make it more robust to formatting than the paper's base models; we did not test a base checkpoint.
- **Our grammar is smaller**: casing (3) × separators (7) × field joins (5) × example joins (3) = 315 formats, 24 sampled. The paper also varies descriptor wording and item enumeration.
- **The paired best − worst interval** in `results/table.md` ignores that best and worst were picked after seeing the data; use the noise-only column for the significance question.

## Run it

```bash
source activate.sh
python 02-prompt-format/run_experiment.py --quick   # 2 formats, 20 examples
python 02-prompt-format/run_experiment.py           # ~25 min on M5 Pro, resumable
python 02-prompt-format/analyze.py                  # tables + plot
```

## Files

| File | What it is |
|---|---|
| `formats.py` | The format grammar and the seeded sampler of 24 formats |
| `run_experiment.py` | Builds few-shot prompts and scores label log-probabilities |
| `analyze.py` | Spread, noise baseline, rank correlation, plot (uses `common/stats.py`) |
| `results/` | `correct.json` (per-example correctness), `table.md`, `summary.json`, plot, example prompts |
| `writeups/` | Replication Report and Replication Playbook (Pages) |
