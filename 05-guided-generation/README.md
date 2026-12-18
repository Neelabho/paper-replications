# Paper 5: Efficient guided generation

Willard and Louf, *Efficient Guided Generation for Large Language Models* (2023), the paper behind Outlines. [arXiv 2307.09702](https://arxiv.org/abs/2307.09702)

**Result: reproduced.** Precomputing, for every state of the regex's finite state machine, which vocabulary tokens are allowed turns the per-token masking cost from a scan of all 151,669 tokens (77 ms) into a lookup (0.06 ms), a 1,287× speed-up, for a one-time 7.1 s index build. Constrained output is 100% valid vs 92% unconstrained, with identical field accuracy.

## Results

Qwen3-1.7B (fp16, MPS), greedy decoding, 100 synthetic invoices, flat JSON regex with 4 fields. 95% Wilson intervals.

| Method | n | Valid output % | Vendor % | Date % | Total % | Currency % | All 4 fields % | Mask ms/token | Total ms/token |
|---|---|---|---|---|---|---|---|---|---|
| Unconstrained | 100 | 92.0 [85.0, 95.9] | 100 [96.3, 100] | 87.0 [79.0, 92.2] | 100 [96.3, 100] | 98.0 [93.0, 99.4] | 85.0 [76.7, 90.7] | – | 43.3 |
| Naive mask (scan vocabulary) | 10 | 100 [72.2, 100] | 100 | 90.0 | 100 | 90.0 | 80.0 | **77.44** | 84.8 |
| Indexed mask (lookup) | 100 | **100 [96.3, 100]** | 100 [96.3, 100] | 87.0 [79.0, 92.2] | 100 [96.3, 100] | 98.0 [93.0, 99.4] | 85.0 [76.7, 90.7] | **0.06** | 44.3 |

- **Index:** 126 FSM states × 151,669 tokens → 2,647,505 allowed (state, token) pairs, built once in 7.1 s.
- **Naive = indexed:** identical text on all 10 invoices run both ways (they must be: same mask, different cost).
- **Against Outlines** (`outlines-core` 0.2.14, its own environment): along 10 constrained paths, my index never allows a token Outlines rejects. Outlines allows 7,526 extra (step, token) pairs, and every one is a non-ASCII Unicode digit or its first bytes: Outlines compiles `\d` with Unicode semantics, interegular as `[0-9]`. See `results/outlines_check.txt`.
- Per-token decoding cost with the index (44.3 ms) is the same as unconstrained (43.3 ms): masking is no longer the bottleneck, which is the paper's O(1) claim. Paper: the naive approach costs O(N) per token in the vocabulary size N.

### What the constraint fixes and what it cannot

- All 8 invalid unconstrained outputs were format slips: 6 totals with one decimal (`2219.7`; the regex forces `2219.70`, same value) and 2 dates written `DD-MM-YYYY`.
- **Forcing a format can turn a wrong answer into a confident-looking wrong answer.** On those 2 dates the model had already started `"03-`; the mask then forced four digits and produced `"0362-03-20"` and `"0120-02-20"`: valid JSON, nonsense dates. Field accuracy is unchanged (both versions are wrong), but the error is now harder to spot.
- The remaining date errors (11) are content errors no regex can fix: picking the due date instead of the invoice date, or reading `06/03/2023` as June 3. Two currency errors are `Rs.` read as USD.

## Run it

```bash
source activate.sh
python 05-guided-generation/fsm.py                   # hand-built date FSM vs interegular
python 05-guided-generation/make_invoices.py         # 100 synthetic invoices (seeded)
python 05-guided-generation/run_experiment.py        # ~8 min on M5 Pro
# cross-check against Outlines in its own environment
(cd 05-guided-generation/outlines-check && uv sync && .venv/bin/python dump_outlines_allowed.py)
python 05-guided-generation/compare_outlines.py
python 05-guided-generation/explain_outlines_diff.py
```

## Files

| File | What it is |
|---|---|
| `fsm.py` | Hand-built date FSM, regex FSM walker over token strings, naive allowed-set scan, index builder |
| `make_invoices.py` | Synthetic invoices: made-up vendors, mixed date formats, 4 currencies |
| `run_experiment.py` | Unconstrained / naive / indexed greedy decoding, validity, field accuracy, timings |
| `outlines-check/` | Separate environment with `outlines-core`; dumps its allowed sets along my paths |
| `compare_outlines.py`, `explain_outlines_diff.py` | Diff the two indexes and explain the difference |
| `results/` | `table.md`, `summary.json`, `outputs.json`, `outlines_check.txt` |
| `writeups/` | Replication Report and Replication Playbook (Pages) |

## Why nested JSON needs more than a regex

A regex compiles to a finite state machine, which has no memory of how many objects or arrays are open. Arbitrarily nested JSON needs that memory (a stack), so it is a context-free language and needs a pushdown automaton. Section 4 of the paper extends the index idea to parsers: it precomputes allowed tokens per parser state using the grammar's terminals, and handles the stack at generation time.
