# Paper Replications

Five ML papers replicated from scratch in 14 days, easy to hard: decoding, evaluation, document retrieval and constrained generation. Every number is reported next to the paper's, with error bars from Paper 3 onwards.

| # | Paper | Folder | Paper's result | Mine |
|---|---|---|---|---|
| 1 | Holtzman et al., *The Curious Case of Neural Text Degeneration* | [01-nucleus-sampling](01-nucleus-sampling) | | |
| 2 | Sclar et al., *Quantifying LMs' Sensitivity to Spurious Features in Prompt Design* | [02-prompt-format](02-prompt-format) | | |
| 3 | Zheng et al., *Judging LLM-as-a-Judge* + Miller, *Adding Error Bars to Evals* | [03-llm-judge](03-llm-judge) | | |
| 4 | Faysse et al., *ColPali* | [04-colpali](04-colpali) | | |
| 5 | Willard and Louf, *Efficient Guided Generation for LLMs* | [05-guided-generation](05-guided-generation) | | |

## Setup (Apple Silicon Mac)

```bash
bash setup.sh          # once: Python 3.12, PyTorch with MPS, Paper 1 models, smoke test
source activate.sh     # in every new Terminal window
```

All downloads and caches live in `.cache/` inside this folder (git-ignored).

| Command | What it does |
|---|---|
| `python smoke_test.py` | Checks the Mac GPU and that the Paper 1 models load |
| `python download_models.py paper2` | Fetches models for a later paper (`paper2`, `paper5`, `all`) |
