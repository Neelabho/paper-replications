# Notes: Prompt format sensitivity

## Pass 1: what does the paper claim, in one sentence?

Few-shot accuracy changes by up to tens of points when only meaning-preserving formatting (separators, casing, spacing) changes, and which format is best is not consistent across models, so evaluations should report a distribution over formats rather than one number.

## Pass 2: the number I will reproduce

Spread (max − min accuracy across formats) per task and model; headline up to 76 points for LLaMA-2-13B, ~10 points on average. Plus: format performance only weakly correlates between models.

## Pass 3: details that mattered

- Score labels by log-probability, not by parsing text. Move any trailing space from the prompt onto the label so " positive" stays one token.
- Keep demonstrations, test examples and label words fixed; vary only the format.
- Compare the spread with the spread that sampling noise alone would create.

## Check yourself

1. **Why log-probabilities instead of parsing generated text?** A parser adds its own failure mode (the model writes "Positive." or a sentence), and that failure would itself depend on the format. Comparing label log-probabilities always yields an answer and isolates the model's preference.
2. **If format rankings barely correlate between models, what does that mean for leaderboards?** A comparison on one fixed prompt partly measures which model happens to like that prompt. Model A can beat B on format 1 and lose on format 2.
3. **How to report an eval so this is visible?** Report min, median and max (or the full distribution) over a sample of formats, with a confidence interval per format and a noise baseline for the spread.
