# Notes: LLM-as-a-Judge + Error Bars

## Pass 1: claims in one sentence each

- Zheng et al.: strong LLMs (GPT-4) used as pairwise judges agree with expert humans about as well as experts agree with each other, but they have position, verbosity and self-enhancement biases.
- Miller: an eval score is an estimate; report its standard error, use paired comparisons when systems answer the same questions, and cluster standard errors when questions come in groups.

## Pass 2: numbers to reproduce

- Table 5: GPT-4 pair vs human 66% (S1) / 85% (S2); human vs human 63% / 81%.
- Table 2: position consistency, GPT-4 65%, GPT-3.5 46.2%, Claude-v1 23.8%.
- Table 3: "repetitive list" attack failure rate, GPT-4 8.7%, GPT-3.5 and Claude-v1 91.3%.

## Pass 3: details that mattered

- The judge sees A then B; to measure position bias, judge again with B then A and map the verdict back to the stored models.
- Paper rule: if the two orders disagree, the final verdict is a tie.
- S1 counts ties as an outcome; S2 keeps only votes where both human and judge picked a winner.
- Several experts voted on the same question, and each question yields several pairs, so observations are not independent: cluster by question.
- Qwen3 thinks by default; `think=False` keeps calls to ~4 s.

## Check yourself

1. **Why does swapping answer order expose bias?** The content is unchanged, so a fair judge gives the same verdict. If the verdict follows the position (A both times), the judge is responding to the slot, not the answer.
2. **Why is a paired comparison more powerful?** Both judges face the same votes, so the variance from easy vs hard items cancels in the difference. Here the paired SE was 2.8 points vs 4.0 unpaired.
3. **Why cluster by question?** Judgements of the same question share its difficulty, so they are correlated. Treating them as independent understates the SE and makes intervals too narrow.
