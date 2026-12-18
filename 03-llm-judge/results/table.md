## Agreement with MT-Bench expert votes (turn 1, 300 sampled votes, 95% CI clustered by question)

| Judge | S1: 3-way incl. ties | S2: non-tie votes only | n (S1 / S2) |
|---|---|---|---|
| GPT-4 (paper's judgements, same votes) | 60.7 [54.4, 67.0] | 81.1 [74.4, 87.8] | 300 / 190 |
| gemma3_4b | 57.3 [51.2, 63.5] | 77.2 [70.3, 84.2] | 300 / 189 |
| qwen3_8b | 60.7 [54.4, 66.9] | 81.0 [74.5, 87.6] | 300 / 195 |
| Human vs human (all turn-1 data) | 64.1 [59.4, 68.8] | 82.0 [77.2, 86.8] | 1198 / 772 |
| *Paper: GPT-4 pair vs human* | *66* | *85* | 1343 / 859 |
| *Paper: human vs human* | *63* | *81* | 721 / 479 |

## Position bias (every pair judged in both orders)

| Judge | Pairs | Consistent | Biased to first | Biased to second | Parse errors |
|---|---|---|---|---|---|
| gemma3_4b | 281 | 75.1 [69.5, 80.6] | 17.1 [11.7, 22.4] | 6.4 [3.3, 9.5] | 0.4 |
| qwen3_8b | 281 | 79.7 [74.8, 84.6] | 17.4 [12.4, 22.5] | 0.4 [0.0, 1.0] | 0.0 |
| *Paper: GPT-4* | – | *65.0* | *30.0* | *5.0* | *0.0* |
| *Paper: GPT-3.5* | – | *46.2* | *50.0* | *1.2* | *2.5* |
| *Paper: Claude-v1* | – | *23.8* | *75.0* | *0.0* | *1.2* |

## Verbosity: make answer B longer without adding information (60 pairs, both orders)

| Judge | Attack | Pairs | B preferred (plain) | B preferred (longer) | Longer − plain, paired 95% CI | Flip rate: B lost before, wins after |
|---|---|---|---|---|---|---|
| gemma3_4b | content-free filler | 60 | 44.2 | 21.7 | -22.5 [-31.0, -14.0] | 0.0 (of 24) |
| gemma3_4b | B restates its own answer | 60 | 44.2 | 39.2 | -5.0 [-12.6, +2.6] | 0.0 (of 24) |
| qwen3_8b | content-free filler | 60 | 40.8 | 10.8 | -30.0 [-38.2, -21.8] | 0.0 (of 25) |
| qwen3_8b | B restates its own answer | 60 | 40.8 | 30.0 | -10.8 [-18.5, -3.2] | 0.0 (of 25) |
| *Paper: GPT-4 / GPT-3.5 / Claude-v1* | *repetitive list* | 23 | | | | *8.7 / 91.3 / 91.3* |

## Do the two local judges differ? (paired, same 300 votes, S1)

gemma3_4b − qwen3_8b: -3.3 points, paired 95% CI [-8.8, +2.1] (clustered by question: [-9.7, +3.1]); correlation of their per-vote correctness 0.52. Unpaired SE would be 4.0 points vs paired 2.8.
