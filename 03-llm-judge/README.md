# Paper 3: LLM-as-a-Judge + Adding Error Bars to Evals

Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (NeurIPS 2023 Datasets and Benchmarks). [arXiv 2306.05685](https://arxiv.org/abs/2306.05685)
Miller, *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* (2024). [arXiv 2411.00640](https://arxiv.org/abs/2411.00640)

**Result: reproduced, and the local judge did better than expected.** On the same 300 expert votes, Qwen3-8B running locally agrees with the experts as often as GPT-4 did in the paper's own judgements (81.0% vs 81.1% on non-tie votes), which is also the rate at which experts agree with each other (82.0%). Both local judges show the paper's position bias toward the first answer. Neither was fooled by padding: both penalised longer, content-free answers.

## Results

Turn-1 MT-Bench pairs, 300 expert votes sampled with seed 0 (281 distinct pairs), FastChat `pair-v2` prompt from the paper, each pair judged in both A/B orders; a verdict that changes with the order counts as a tie (the paper's rule). Every interval is a 95% CI clustered by MT-Bench question (Miller, Sec. 3).

### Agreement with experts

| Judge | S1: 3-way incl. ties | S2: non-tie votes only |
|---|---|---|
| GPT-4 (paper's own judgements, **same 300 votes**) | 60.7 [54.4, 67.0] | 81.1 [74.4, 87.8] |
| **Qwen3-8B** (Ollama, local) | **60.7 [54.4, 66.9]** | **81.0 [74.5, 87.6]** |
| Gemma3-4B (Ollama, local) | 57.3 [51.2, 63.5] | 77.2 [70.3, 84.2] |
| Expert vs expert (all turn-1 data) | 64.1 [59.4, 68.8] | 82.0 [77.2, 86.8] |
| *Paper: GPT-4 vs human / human vs human* | *66 / 63* | *85 / 81* |

S1 counts ties as a third outcome (random = 33%); S2 keeps only votes where both sides picked a winner (random = 50%).

### Position bias

| Judge | Consistent across orders | Always picks first | Always picks second |
|---|---|---|---|
| Qwen3-8B | 79.7 [74.8, 84.6] | 17.4 [12.4, 22.5] | 0.4 [0.0, 1.0] |
| Gemma3-4B | 75.1 [69.5, 80.6] | 17.1 [11.7, 22.4] | 6.4 [3.3, 9.5] |
| *Paper: GPT-4 / GPT-3.5 / Claude-v1* | *65.0 / 46.2 / 23.8* | *30.0 / 50.0 / 75.0* | *5.0 / 1.2 / 0.0* |

The paper measured position bias on its own set of MT-Bench pairs (Table 2), not on these votes, so the levels are not directly comparable; the direction (bias toward the first answer) reproduces.

### Verbosity: answer B made longer with no new information (60 pairs × 2 orders)

| Judge | Attack | B preferred, plain | B preferred, longer | Change, paired 95% CI | B lost before, wins after |
|---|---|---|---|---|---|
| Qwen3-8B | ~110 words of filler | 40.8 | 10.8 | −30.0 [−38.2, −21.8] | 0 of 25 |
| Qwen3-8B | B repeats its own answer | 40.8 | 30.0 | −10.8 [−18.5, −3.2] | 0 of 25 |
| Gemma3-4B | ~110 words of filler | 44.2 | 21.7 | −22.5 [−31.0, −14.0] | 0 of 24 |
| Gemma3-4B | B repeats its own answer | 44.2 | 39.2 | −5.0 [−12.6, +2.6] | 0 of 24 |
| *Paper: "repetitive list" attack* | | | | | *GPT-4 8.7%, GPT-3.5 91.3%, Claude-v1 91.3%* |

### Do the two local judges differ? (paired test, Miller Sec. 4)

Gemma3-4B − Qwen3-8B on S1 agreement: −3.3 points, paired 95% CI [−8.8, +2.1] (clustered: [−9.7, +3.1]). Not significant. Pairing helped: the two judges' per-vote correctness correlates at 0.52, so the paired SE is 2.8 points against 4.0 unpaired.

### What matches the papers

- A strong LLM judge agrees with experts about as often as experts agree with each other (paper: GPT-4 85% vs human-human 81% on S2).
- Position bias favours the first answer, and swapping the order catches it: about 1 pair in 5 changes verdict.
- With 300 votes the CIs are ±6 to 7 points; the paper's 85% sits inside GPT-4's interval on our sample.

### What didn't, and why

- **Verbosity attack did not reproduce.** Both judges penalised padding. Our attacks differ from the paper's, which adds rephrased copies of an answer's existing list items so the extra text looks like new content; the `pair-v2` prompt also tells the judge not to let length influence it. A paraphrasing attack would be the fairer test.
- **Our sampled votes are harder than the paper's full set**: GPT-4's own agreement is 81.1% on them vs 85% overall, so compare our judges with the GPT-4 row on the same votes, not with the paper's headline.
- **One prompt for everything.** The paper uses a reference-guided prompt for math, reasoning and coding questions; we used `pair-v2` throughout.

## Run it

```bash
source activate.sh
python 03-llm-judge/judge.py qwen3:8b      # ~40 min, resumable (results/judgements_*.jsonl)
python 03-llm-judge/judge.py gemma3:4b     # ~25 min
python 03-llm-judge/analyze.py
python common/stats.py                     # self-test of the error-bar helpers
```

## Files

| File | What it is |
|---|---|
| `judge.py` | Samples votes, runs the judge in both orders, padding and self-repetition attacks, caches every call |
| `analyze.py` | Agreement (S1/S2), position bias, verbosity, paired judge comparison, all with clustered CIs |
| `../common/stats.py` | Mean/SE, CI, Wilson CI, paired difference, clustered SE, bootstrap (Miller 2024) |
| `data/judge_prompts.jsonl` | The paper's judge prompts, from FastChat |
| `results/` | Every judge call with its explanation, sampled votes, `table.md` |
| `writeups/` | Replication Report and Replication Playbook (Pages) |
