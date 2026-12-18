| Retriever | nDCG@5 (bootstrap 95% CI) | Recall@1 | Paper's DocVQA nDCG@5 |
|---|---|---|---|
| BM25 on Tesseract OCR (mine) | 29.9 [26.0, 33.8] | 26.6 | 36.8 (BM25 on Unstructured+OCR) |
| ColPali v1.3 + my MaxSim | 52.6 [48.6, 56.6] | 44.4 | 54.4 (ColPali v1.0) |

ColPali − BM25, paired: +22.7 points [+19.2, +26.1]. My MaxSim vs `colpali-engine` scorer: max |diff| 0.0000, same top-1 page on 100% of 50 queries. Embedding speed 5.90 s/page on mps. Index size: 1031 vectors x 128 dims per page = 258 KB (fp16) vs 0.25 KB for one 128-d vector.
