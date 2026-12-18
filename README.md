# Paper Replications

Five ML papers replicated from scratch, easy to hard: decoding, evaluation, document retrieval and constrained generation. Every number is reported next to the paper's, with error bars from Paper 2 onwards. All runs on one Apple M5 Pro laptop (24 GB).

| # | Paper | Folder | Paper's result | Mine | Verdict |
|---|---|---|---|---|---|
| 1 | Holtzman et al., *The Curious Case of Neural Text Degeneration* | [01-nucleus-sampling](01-nucleus-sampling) | Greedy ends in a loop 73.7%; nucleus 0.4%; nucleus perplexity closest to human | Greedy 68%; nucleus 0%; nucleus perplexity closest to human (18.0 vs 19.9) | Reproduced |
| 2 | Sclar et al., *Quantifying LMs' Sensitivity to Spurious Features in Prompt Design* | [02-prompt-format](02-prompt-format) | Spreads up to 76 points; weak cross-model correlation | Spreads up to 53 points (Qwen3-0.6B); 1.7B within noise; ρ = −0.42 to +0.23 | Reproduced for 0.6B, partly for 1.7B |
| 3 | Zheng et al., *Judging LLM-as-a-Judge* + Miller, *Adding Error Bars to Evals* | [03-llm-judge](03-llm-judge) | GPT-4 vs experts 85% (non-tie); experts vs experts 81% | Local Qwen3-8B 81.0% [74.5, 87.6] = GPT-4 on the same votes (81.1%); verbosity bias not reproduced | Reproduced (bias claim partly) |
| 4 | Faysse et al., *ColPali* | [04-colpali](04-colpali) | DocVQA nDCG@5: ColPali 54.4, BM25 on OCR 36.8 | ColPali 52.6 [48.6, 56.6], BM25 29.9 | Reproduced |
| 5 | Willard and Louf, *Efficient Guided Generation for LLMs* | [05-guided-generation](05-guided-generation) | O(1) per-token masking vs O(N) vocabulary scan | 0.06 ms vs 77 ms per token (1,287×); 100% valid JSON vs 92%; same field accuracy | Reproduced |

Each folder has `README.md` (results first), `notes.md` (three-pass reading notes and check-yourself answers), the code, `results/`, and `writeups/` with two Pages documents:

- **NN Replication Report** in the ML Reproducibility Challenge format: reproducibility summary, claims tested, methodology, results next to the paper's, what did and did not reproduce.
- **NN Replication Playbook**: how replicators work in general, then this replication step by step with the decisions, checks and fixes.

## Website page

`website/replications.html` is a self-contained research page (findings vs the published papers, one card per paper, figures in `website/img/`) ready to drop into a personal site. Replace `[YOUR NAME]` in the header and footer.

## Environments (one per conflicting dependency set)

| Environment | Used for | Location |
|---|---|---|
| Main | Papers 1, 2, 3, 5 (PyTorch, transformers, datasets, interegular, ollama) | `.venv`, `pyproject.toml` |
| ColPali | Paper 4 (`colpali-engine` pins its own transformers) | `04-colpali/.venv`, `04-colpali/pyproject.toml` |
| Outlines reference | Paper 5 cross-check only (`outlines-core`) | `05-guided-generation/outlines-check/.venv` |
| Write-ups | Building the Pages documents (`python-docx`, then Pages via AppleScript) | `tooling/pages-docs/.venv` |

All model and dataset downloads and caches live in `.cache/` inside this folder (git-ignored). Open `Paper Replications.code-workspace` in VS Code: each environment is its own workspace folder with its interpreter preselected.

## Setup (Apple Silicon Mac)

```bash
bash setup.sh          # once: Python 3.12, PyTorch with MPS, Paper 1 models, smoke test
source activate.sh     # in every new Terminal window
```

| Command | What it does |
|---|---|
| `python smoke_test.py` | Checks the Mac GPU and that the Paper 1 models load |
| `python download_models.py paper2` | Fetches models for a later paper (`paper2`, `paper5`, `all`) |
| `python common/stats.py` | Self-test of the shared error-bar helpers |
| `tooling/pages-docs/.venv/bin/python tooling/pages-docs/build_docs.py N` | Rebuilds paper N's two Pages write-ups from its results |

## Lessons from running all five on one laptop

- Run GPU jobs one at a time on 24 GB; two models at once pushed the machine into swap and every job stalled.
- Make every long run resumable: a sleep at 1% battery cost 8 hours once, and caching finished pieces to disk made it a restart, not a redo.
- Ask the model for last-position logits only when you only need the next token: it took one script from 11 GB to a few.
