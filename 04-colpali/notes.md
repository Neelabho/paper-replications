# Notes: ColPali

## Pass 1: claim in one sentence

Embedding page images directly with a vision-language model and scoring with late interaction (ColBERT-style MaxSim) retrieves document pages better than OCR-then-text pipelines, especially on visually rich pages, while staying fast at query time.

## Pass 2: the number to reproduce

Table 2, DocVQA column: ColPali nDCG@5 = 54.4 vs BM25 on Unstructured + OCR = 36.8.

## Pass 3: details that mattered

- Each page becomes ~1,030 patch vectors (1,024 image patches + a few text tokens), each 128-d and L2-normalised.
- MaxSim: for every query token, the best dot product over all page vectors; sum over query tokens.
- Padded query tokens come back as zero vectors; they add 0 to the sum, so drop or ignore them.
- nDCG@5 with one relevant page per query is 1 / log2(rank + 1) if the page is in the top 5, else 0.

## Check yourself

1. **What can MaxSim match that a single-vector cosine cannot?** Each query word finds its own best region of the page (a table cell, a logo, a heading) instead of everything being averaged into one vector, so a small detail can drive the match.
2. **Why nDCG@5 instead of accuracy?** It rewards putting the right page high in the list, with partial credit for rank 2 to 5, which is what a reader or a RAG pipeline consuming the top 5 cares about.
3. **What does a multi-vector index cost?** About 1,031 vectors per page instead of 1: here 258 KB per page in fp16 vs 0.25 KB, roughly 1,000× the storage, and scoring cost grows with it.
