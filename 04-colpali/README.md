# Paper 4: ColPali document retrieval

Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models* (2024). [arXiv 2407.01449](https://arxiv.org/abs/2407.01449)

**Result: reproduced.** Retrieving page images directly with ColPali reaches nDCG@5 = 52.6 on ViDoRe DocVQA (paper: 54.4), 22.7 points above BM25 on the OCR text of the same pages. My own MaxSim scorer matches `colpali-engine` exactly.

## Results

500 queries over 500 page images (`vidore/docvqa_test_subsampled`), OCR text from `vidore/docvqa_test_subsampled_tesseract`. Bootstrap 95% CIs over queries (10,000 resamples).

| Retriever | nDCG@5 | Recall@1 | Paper, DocVQA nDCG@5 |
|---|---|---|---|
| BM25 on Tesseract OCR (mine) | 29.9 [26.0, 33.8] | 26.6 | 36.8 (BM25 on Unstructured + OCR) |
| ColPali v1.3 + my MaxSim | **52.6 [48.6, 56.6]** | 44.4 | 54.4 (ColPali v1.0) |

- **ColPali − BM25, paired by query:** +22.7 points [+19.2, +26.1].
- **MaxSim check:** my implementation vs `ColPaliProcessor.score_multi_vector` on 50 queries × 500 pages: max absolute difference 0.0000, same top page for 50/50 queries.
- **Speed and storage:** 5.9 s per page to embed on the Mac GPU (bf16; about 50 min for 500 pages). Each page is 1,031 vectors × 128 dims = 258 KB in fp16, about 1,000× the 0.25 KB of a single 128-d vector per page.
- **Who wins where:** ColPali finds the right page at rank 1 while BM25 misses the top 5 on 78 queries; the reverse happens on 2.

![error analysis](results/error_analysis.png)

### Error analysis: 10 queries ColPali wins and BM25 loses

| Query | BM25 rank | What the page is |
|---|---|---|
| Which meeting is expected to have the highest 'attendance'? | 83 | Table: the answer is a comparison across rows |
| What is No. 2-26 of subheading H? | 8 | Faint typewritten scan |
| Which is the railways company? | 42 | Ticket in display type; "Coach Lines", no word "railway" |
| What Tobacco brand of GPI is shown in the picture? | 6 | Photo; the brand appears only on a product image |
| Which year's Budget was this? | 59 | Typewritten financial table |
| What is the order no.? | 419 | Faded carbon copy: Tesseract read 10 words from the page |
| What is the fullform of AAN? | 11 | Table row |
| What is the number of live births for Alabama? | 429 | Handwritten table |
| Which work area is this related? | 24 | Typed form with field labels |
| Whose contact is given at the end? | 40 | Answer depends on position on the page |

Pattern: OCR fails on handwriting, faint scans and display type; BM25 cannot use layout (tables, "at the end") or pictures. ColPali reads the page image, so none of these hurt it.

### What didn't match, and why

- **BM25 is 7 points lower than the paper's** (29.9 vs 36.8). The paper's baseline uses the Unstructured toolkit (layout-aware chunking plus OCR) on the same pages; we used the raw Tesseract text ViDoRe ships, which is noisier. Our tokenizer is a plain lowercase alphanumeric split with no stemming.
- **ColPali is 1.8 points lower** (52.6 vs 54.4), inside our CI. We used ColPali v1.3, a later checkpoint, so this is not the identical model.

## Run it

Paper 4 has its own environment because `colpali-engine` pins its own `transformers` version.

```bash
source activate.sh && deactivate     # keep caches inside the project, leave the main env
cd 04-colpali
uv sync                              # creates 04-colpali/.venv
.venv/bin/python retrieval.py        # ~55 min first time; embeddings cached in cache/
```

## Files

| File | What it is |
|---|---|
| `retrieval.py` | Data loading, BM25, my nDCG@5, ColPali embedding, my MaxSim, library check, CIs, error analysis |
| `pyproject.toml`, `uv.lock` | This paper's own environment |
| `cache/` | Page and query embeddings (git-ignored, 257 MB) |
| `results/` | `table.md`, `results.json`, `error_analysis.json`, `error_analysis.png`, page thumbnails |
| `writeups/` | Replication Report and Replication Playbook (Pages) |
