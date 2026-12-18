## Spread across 24 formats (accuracy %, 200 examples each)
| Task | Model | Min | Median | Max | Spread | Noise-only spread (95th pct) | Best − worst, paired 95% CI | Default format |
|---|---|---|---|---|---|---|---|---|
| SST-2 | Qwen3-0.6B | 61.0 | 82.7 | 89.5 | **28.5** | 14.5 | 28.5 [20.6, 36.4] | 84.5 |
| SST-2 | Qwen3-1.7B | 81.5 | 90.5 | 93.5 | **12.0** | 11.5 | 12.0 [6.9, 17.1] | 86.0 |
| BoolQ | Qwen3-0.6B | 43.5 | 57.0 | 65.5 | **22.0** | 18.0 | 22.0 [12.8, 31.2] | 60.5 |
| BoolQ | Qwen3-1.7B | 60.0 | 70.5 | 73.5 | **13.5** | 16.5 | 13.5 [6.7, 20.3] | 72.0 |
| AG News | Qwen3-0.6B | 23.5 | 64.0 | 76.5 | **53.0** | 18.0 | 53.0 [43.4, 62.6] | 67.0 |
| AG News | Qwen3-1.7B | 65.5 | 75.0 | 82.5 | **17.0** | 15.5 | 17.0 [11.4, 22.6] | 78.5 |

## Do models agree on which format is best?
| Task | Spearman ρ of format accuracies (0.6B vs 1.7B) | Same best format? | 0.6B's best format, rank for 1.7B |
|---|---|---|---|
| SST-2 | -0.42 | no | 18 of 24 |
| BoolQ | -0.14 | no | 5 of 24 |
| AG News | +0.23 | no | 5 of 24 |

## Format details
| Task | Model | Default format accuracy, 95% CI | Best format | Worst format |
|---|---|---|---|---|
| SST-2 | Qwen3-0.6B | 84.5 [79.5, 89.5] | `title|':\n'|' '|'\n\n\n'` | `title|':: '|' || '|'\n'` |
| SST-2 | Qwen3-1.7B | 86.0 [81.2, 90.8] | `lower|':: '|' '|'\n'` | `upper|':\n'|' || '|'\n\n'` |
| BoolQ | Qwen3-0.6B | 60.5 [53.7, 67.3] | `lower|' = '|' '|'\n\n'` | `upper|'::\n'|'; '|'\n\n\n'` |
| BoolQ | Qwen3-1.7B | 72.0 [65.8, 78.2] | `title|':\n'|' '|'\n\n\n'` | `upper|' '|' '|'\n\n\n'` |
| AG News | Qwen3-0.6B | 67.0 [60.5, 73.5] | `upper|' '|' '|'\n\n\n'` | `lower|':: '|'\n\n'|'\n\n'` |
| AG News | Qwen3-1.7B | 78.5 [72.8, 84.2] | `lower|'::\n'|'\n\n'|'\n\n'` | `upper|':\n'|' || '|'\n\n'` |
