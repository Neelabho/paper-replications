"""Write-ups for Paper 4: ColPali."""
import json

from common_text import ACCENTS, HOW_REPLICATORS_WORK, md_table

ACC = ACCENTS[4]
TITLE = "ColPali: Efficient Document Retrieval with Vision Language Models"
CITE = "Faysse, Sibille, Wu, Omrani, Viaud, Hudelot and Colombo, 2024. arXiv:2407.01449"


def report(folder):
    r = folder / "results"
    res = json.loads((r / "results.json").read_text())
    table = md_table(r / "table.md")
    err = json.loads((r / "error_analysis.json").read_text())
    d, lo, hi = res["paired_diff"]
    return dict(file="04 Replication Report", accent=ACC, callout_fill="EAF2FB",
                title=f"Replication Report: {TITLE}",
                subtitle=f"{CITE}  ·  Reproduced on an Apple M5 Pro, December 2026  ·  Format: ML Reproducibility Challenge report",
                blocks=[
        ["h1", "Reproducibility summary"],
        ["h2", "Scope of reproducibility"],
        ["p", "The paper claims that retrieving document pages from their images with a vision-language model and "
              "late-interaction scoring (ColPali) beats text retrieval over OCR output, reporting nDCG@5 = 54.4 on "
              "DocVQA against 36.8 for BM25 on OCR text. We test that number and the mechanism behind it."],
        ["h2", "Methodology"],
        ["p", "500 queries over 500 page images from the ViDoRe DocVQA subset. A BM25 baseline over the Tesseract "
              "text that ViDoRe provides; ColPali v1.3 embeddings computed on the Mac GPU; MaxSim and nDCG@5 written "
              "from their definitions; bootstrap confidence intervals; error analysis on the pages where the two "
              "retrievers disagree."],
        ["h2", "Results"],
        ["p", f"ColPali reaches nDCG@5 = **{100 * res['colpali'][0]:.1f}** [{100 * res['colpali'][1]:.1f}, "
              f"{100 * res['colpali'][2]:.1f}] (paper 54.4); BM25 on OCR reaches {100 * res['bm25'][0]:.1f} "
              f"(paper 36.8). ColPali leads by {100 * d:.1f} points, paired CI [{100 * lo:.1f}, {100 * hi:.1f}]. "
              f"On {err['n_wins']} queries ColPali ranks the right page first while BM25 misses the top 5; the "
              f"reverse happens on {err['n_losses']}."],
        ["h2", "What was easy"],
        ["p", "Data and weights are public and ungated. MaxSim is three lines. The library scorer gave an exact "
              "reference to check against."],
        ["h2", "What was difficult"],
        ["p", f"Compute: {res['sec_per_page']:.1f} s per page on a laptop GPU, so embedding took about 50 minutes and "
              "needed most of the free memory. colpali-engine pins its own transformers version, so the paper got "
              "its own environment. The paper's OCR baseline uses a commercial-grade pipeline we could not match "
              "exactly."],
        ["h2", "Communication with original authors"],
        ["p", "None."],

        ["h1", "1  Claims tested"],
        ["table", [["#", "Claim", "Evidence that would support it", "Verdict"],
                   ["C1", "ColPali reaches ~54 nDCG@5 on DocVQA", "Our number within CI of 54.4", f"Supported: {100 * res['colpali'][0]:.1f} [{100 * res['colpali'][1]:.1f}, {100 * res['colpali'][2]:.1f}]"],
                   ["C2", "Image retrieval beats OCR + BM25", "Paired difference > 0", f"Supported: +{100 * d:.1f} points"],
                   ["C3", "Late interaction lets small regions drive the match", "Wins concentrated on tables, figures, poor scans", "Supported by error analysis"]]],

        ["h1", "2  Methodology"],
        ["bullets", ["**nDCG@5** with one relevant page: 1 / log2(rank + 1) if the page is in the top 5, else 0; "
                     "averaged over queries.",
                     "**MaxSim:** for each query token, the highest dot product with any page vector; summed over "
                     "query tokens. Computed for all 500 × 500 query-page pairs with one einsum.",
                     "**Check:** my scores vs colpali-engine's score_multi_vector on 50 queries × 500 pages.",
                     "**CIs:** percentile bootstrap over queries (10,000 resamples); paired difference per query."]],
        ["code", "def maxsim(q, d):          # q: (query tokens, 128), d: (page vectors, 128)\n"
                 "    return (q @ d.T).max(dim=1).values.sum()"],

        ["h1", "3  Results"],
        ["table", table],
        ["p", f"MaxSim check: maximum absolute difference {res['maxsim_vs_library_max_abs_diff']:.4f}; same top-1 "
              f"page on {100 * res['maxsim_vs_library_same_top1']:.0f}% of queries. Index size "
              f"{res['storage']['colpali_vectors_per_page']:.0f} vectors × 128 dims per page = "
              f"{res['storage']['colpali_bytes_per_page_fp16'] / 1024:.0f} KB in fp16, versus 0.25 KB for a single "
              "128-d vector."],
        ["image", str(r / "error_analysis.png"), 6.6, "Figure 1. Ten queries where ColPali ranks the right page first and BM25 on OCR misses the top 5."],
        ["h2", "Why ColPali wins on these pages"],
        ["table", [["Failure of the OCR pipeline", "Examples"],
                   ["OCR cannot read the page", "Handwritten table (live births, BM25 rank 429); faded carbon copy where Tesseract read 10 words (order no., rank 419)"],
                   ["Layout carries the answer", "Comparisons across table rows (meeting attendance); “whose contact is given at the end”"],
                   ["The answer is in a picture", "Tobacco brand visible only on a product photo"],
                   ["No word overlap", "“railways company” vs a ticket from “Coach Lines”"]]],

        ["h1", "4  Discussion"],
        ["bullets", ["The headline reproduces within the confidence interval, with a later checkpoint (v1.3).",
                     "BM25 is 7 points below the paper's baseline: the paper's OCR used the Unstructured toolkit with "
                     "layout-aware processing, while we used ViDoRe's raw Tesseract text and a plain tokenizer.",
                     "The price of the gain is storage: about 1,000 vectors per page. The paper's own discussion of "
                     "token pooling and the later ColQwen2 models address this."]],
        ["h1", "5  Reproduce"],
        ["code", "cd 04-colpali\nuv sync\n.venv/bin/python retrieval.py"],
    ])


def playbook(folder):
    return dict(file="04 Replication Playbook", accent=ACC, callout_fill="EAF2FB",
                title="Replication Playbook: ColPali",
                subtitle="How a replicator works through a retrieval paper on a laptop, step by step, with the decisions, checks and fixes from this run",
                blocks=[
        ["callout", "Part A is the general practice of people who replicate ML papers. Part B applies it to "
                    "ColPali, the heaviest model in the set, in the order the work was done."],
        ["h1", "Part A  How replicators work"],
        ["numbered", HOW_REPLICATORS_WORK],
        ["h1", "Part B  This replication, in order"],
        ["h2", "Step 1  Read and find the number"],
        ["bullets", ["**Claim:** page-image retrieval with late interaction beats OCR-then-text retrieval.",
                     "**Number:** Table 2, DocVQA column: ColPali 54.4 nDCG@5; BM25 on Unstructured + OCR 36.8.",
                     "**Benchmark:** ViDoRe's DocVQA subset, 500 queries. The official CLI is being retired, so "
                     "write the scorer yourself."]],
        ["h2", "Step 2  Give the paper its own environment"],
        ["p", "colpali-engine pins a transformers version that conflicts with the main environment. A separate uv "
              "project in 04-colpali/ (its own pyproject.toml, uv.lock and .venv) keeps the two apart, while the "
              "shared activate.sh still points model and dataset caches at the project's .cache folder."],
        ["code", "cd 04-colpali\nuv sync            # 04-colpali/.venv with colpali-engine, torch, rank-bm25"],
        ["h2", "Step 3  Baseline first"],
        ["bullets", ["BM25 over the OCR text, lowercase alphanumeric tokens.",
                     "nDCG@5 from its formula, tested on the baseline before the expensive model runs.",
                     "Result in seconds: 29.9 nDCG@5, a number to beat."]],
        ["h2", "Step 4  Embed once, cache, then experiment"],
        ["bullets", ["Pages embedded in bf16 on the Mac GPU, 4 at a time: 5.9 s per page, about 50 minutes.",
                     "Embeddings saved to cache/ so scoring, plots and error analysis rerun in seconds.",
                     "Drop zero vectors from padded query tokens (they add nothing to MaxSim but cost memory)."]],
        ["h2", "Step 5  Check MaxSim against the library"],
        ["p", "My einsum-based MaxSim and colpali-engine's score_multi_vector agree to four decimal places and give "
              "the same top page on every one of 50 queries. Only then are the nDCG numbers trusted."],
        ["h2", "Step 6  Problems hit and fixes"],
        ["table", [["Problem", "Fix"],
                   ["Not enough free memory beside the LLM judge", "Waited until the large judge finished; ran ColPali beside the small one"],
                   ["Reloading the cache failed (PyTorch 2.6+ loads weights only by default)", "Load our own cache file with weights_only=False"],
                   ["Figure titles overlapped page thumbnails", "Taller figure and more vertical padding"]]],
        ["h2", "Step 7  Error analysis: look at the pages"],
        ["p", "Numbers say ColPali wins; pages say why. Ten queries where ColPali ranks the right page first and BM25 "
              "misses the top 5 fall into four groups: unreadable OCR (handwriting, faded copies), layout-dependent "
              "answers (tables, “at the end”), answers in pictures, and no word overlap."],
        ["h2", "Step 8  Check yourself"],
        ["numbered", ["**What can MaxSim match that one vector cannot?** Each query word picks its own best page "
                      "region, so a small table cell or logo can drive the score instead of being averaged away.",
                      "**Why nDCG@5?** It rewards ranking the page high in the list a reader or RAG system actually "
                      "uses, with partial credit below rank 1.",
                      "**Storage cost?** ~1,031 vectors per page: 258 KB vs 0.25 KB, about 1,000×."]],
        ["h2", "Step 9  What to try next"],
        ["bullets", ["ColQwen2 (smaller, faster) on the same benchmark.",
                     "Token pooling to cut storage, and its cost in nDCG.",
                     "The roadmap stretch: 20 annual-report pages and 30 hand-written queries."]],
    ])
