| Method | n | Valid output % (95% CI) | Vendor % | Date % | Total % | Currency % | All 4 fields % | Mask ms/token | Total ms/token |
|---|---|---|---|---|---|---|---|---|---|
| unconstrained | 100 | 92.0 [85.0, 95.9] | 100.0 [96.3, 100.0] | 87.0 [79.0, 92.2] | 100.0 [96.3, 100.0] | 98.0 [93.0, 99.4] | 85.0 [76.7, 90.7] | 0.00 | 43.3 |
| naive | 10 | 100.0 [72.2, 100.0] | 100.0 [72.2, 100.0] | 90.0 [59.6, 98.2] | 100.0 [72.2, 100.0] | 90.0 [59.6, 98.2] | 80.0 [49.0, 94.3] | 77.44 | 84.8 |
| indexed | 100 | 100.0 [96.3, 100.0] | 100.0 [96.3, 100.0] | 87.0 [79.0, 92.2] | 100.0 [96.3, 100.0] | 98.0 [93.0, 99.4] | 85.0 [76.7, 90.7] | 0.06 | 44.3 |

Index build (one-time): 7.1 s for 126 live states x 151669 tokens (2647505 allowed (state, token) pairs); decoding the vocabulary took 0.3 s. Naive and indexed masks produced identical text on 10/10 invoices. Masking speed-up per token: 1287x.
