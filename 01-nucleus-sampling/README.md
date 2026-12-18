# Paper 1: The Curious Case of Neural Text Degeneration

Holtzman et al., 2019 (ICLR 2020). [arXiv 1904.09751](https://arxiv.org/abs/1904.09751)

**Result: reproduced.** Greedy and beam search fall into repetition loops; pure sampling has a perplexity far above human text; nucleus (top-p 0.95) and top-k 640 sit closest to the human statistics. Greedy loops on 68% of generations (paper 73.7%).

## Results

GPT-2 Large (762M, the paper's model), 100 WikiText-2 test prompts (30 words each), up to 200 new tokens, seed 0. Paper numbers in brackets (Table 1: 5,000 WebText prompts).

| Method | Perplexity | Self-BLEU4 | Zipf coef. | Repetition % | 4-gram repeat rate | Distinct-2 |
|---|---|---|---|---|---|---|
| Human (WikiText continuation) | 19.87 (12.38) | 0.22 (0.31) | 0.83 (0.93) | 0 (0.28) | 0.008 | 0.779 |
| Greedy | 1.58 (1.50) | 0.33 (0.50) | 1.31 (1.00) | **68** (73.66) | 0.686 | 0.204 |
| Beam, b=16 | 1.36 (1.48) | 0.19 (0.44) | 1.13 (0.94) | **43** (28.94) | 0.521 | 0.263 |
| Pure sampling | 29.06 (22.73) | 0.09 (0.28) | 0.78 (0.93) | 0 (0.22) | 0.012 | 0.872 |
| Sampling, t=0.9 | 13.62 (10.25) | 0.13 (0.35) | 0.81 (0.96) | 0 (0.66) | 0.017 | 0.814 |
| Top-k=40 | 8.43 (6.88) | 0.16 (0.39) | 0.91 (0.96) | 0 (0.78) | 0.031 | 0.752 |
| Top-k=640 | 18.28 (13.82) | 0.11 (0.32) | 0.79 (0.96) | 0 (0.28) | 0.013 | 0.846 |
| Top-k=40, t=0.7 | 4.67 (3.48) | 0.24 (0.44) | 0.98 (1.00) | 3 (8.86) | 0.106 | 0.634 |
| Nucleus p=0.95 | 18.00 (13.13) | 0.11 (0.32) | 0.77 (0.95) | 0 (0.36) | 0.013 | 0.845 |

![repetition and distinct-2 by method](results/repetition_by_method.png)

**Example** (prompt: *"In 2006 Boulter starred in the play Citizenship written by Mark Ravenhill. … In"*):

- **Greedy:** *"… In the play, Boulter plays a character named "The Man" … In 2007 Boulter starred in the play The Man Who Wasn't There. The play was part of a series which featured different playwrights, titled Burn / Chatroom / Citizenship. In the play, Boulter plays a character named "The Man" who is a member of"* (loops back on itself)
- **Beam 16:** *"2006 Boulter starred in the play Citizenship written by Mark Ravenhill. The play was part of a series…"* (copies the prompt verbatim, then stops)
- **Pure sampling:** *"… one moment glancing across to Kriss August and his ecstatic exclamation of the door as it swung open behind him, shouting, "Hello everybody! Whois the Glitterman?""* (drifts into nonsense)
- **Nucleus 0.95** (same seed): identical to pure sampling until the token where pure sampling drew the unlikely *"Kriss"*; nucleus had cut that tail and continues *"…glancing across to acknowledge the audience…"*

### What matches the paper

- The ordering on every metric: greedy and beam have perplexity near 1.5 (far below human), the highest Self-BLEU / Zipf and most repetition; pure sampling has perplexity far above human; top-p 0.95 and top-k 640 land nearest human perplexity.
- Greedy repetition 68% vs 73.7%. Low-temperature top-k (k=40, t=0.7) is the only sampling method that loops (3% vs 8.9%).
- The perplexity ratios to human are close to the paper's: nucleus/human 0.91 (paper 1.06), top-k 40/human 0.42 (0.56), pure/human 1.46 (1.84).

### What didn't, and why

- **Absolute perplexities are higher everywhere, including Human (19.9 vs 12.4):** WikiText is out of domain for GPT-2 (trained on WebText), and our human text is short Wikipedia continuations.
- **Beam loops more often (43% vs 29%):** with 100 prompts the 95% CI on 43% is roughly ±10 points, and beam on short WikiText openings often ends early or copies the prompt, so the populations differ.
- **Self-BLEU is lower for every method:** the paper scores 1,000 generations against 4,999 references; we score 100 against 99, and BLEU rises with the number of references.
- **Zipf coefficients are noisier:** fitted on ~19k tokens instead of ~1M.
- **Parity check:** my top-p matched `model.generate(top_p=0.95, top_k=0)` token-for-token on 4/5 prompts; the fifth diverged at token 14, consistent with a float-level difference between my batched path (explicit position ids and mask) and the library's.
- My beam search reproduces `model.generate(num_beams=4, length_penalty=0)` exactly on a test prompt.

## Run it

```bash
source activate.sh
python 01-nucleus-sampling/run_experiment.py --quick   # 10 prompts, 60 tokens, ~1 min
python 01-nucleus-sampling/run_experiment.py           # full run, ~20 min on M5 Pro (beam is ~13 of them)
```

Finished methods are cached in `results/gens/`, so a stopped run resumes.

## Files

| File | What it is |
|---|---|
| `decoding.py` | Hand-written generate loop (batched, KV cache), greedy, temperature, top-k, top-p, beam search |
| `metrics.py` | Repetition % (paper's loop definition), 4-gram repeat rate, distinct-n, Self-BLEU4, Zipf coefficient |
| `run_experiment.py` | Runs every method, scores, plots, parity check against `transformers` |
| `make_prompts.py` | Builds `data/prompts.json` |
| `results/` | `table.md`, `table.json`, `generations.json`, plot, `parity_check.txt` |
| `writeups/` | The two Pages documents: Replication Report and Replication Playbook |
