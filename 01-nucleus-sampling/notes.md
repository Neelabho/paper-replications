# Notes: Nucleus sampling

## Pass 1 (15 min): what does the paper claim, in one sentence?

Maximization-based decoding (greedy, beam) makes text bland and repetitive, and sampling from the full distribution makes it incoherent because of the unreliable low-probability tail; sampling from the smallest set of tokens holding p of the mass (nucleus sampling) gives text whose statistics are closest to human text.

## Pass 2 (45 min): the number or table I will reproduce

Table 1 (Section 4.1): perplexity, Self-BLEU4, Zipf coefficient and Repetition % for each decoding method with GPT-2 Large, 200-token generations. Headline numbers: greedy 73.66% repetition, beam 28.94%, nucleus 0.36%, human perplexity 12.38 vs nucleus 13.13.

Repetition % (Figure 9 caption): a phrase of at least 2 tokens repeated at least 3 times at the end of the generation.

## Pass 3: details that mattered while building

- Top-p must always keep the most likely token: drop a token only if the mass *before* it already reaches p.
- Temperature divides the logits before the softmax and before the top-k / top-p cut.
- Beam search with no length penalty prefers short outputs: one beam ended after 3 tokens (" in the ...").
- Without a KV cache, beam 16 x 200 tokens recomputes the whole prefix every step: about 3.5 hours for 100 prompts. With a reordered cache: 13 minutes.

## Check yourself

1. **Why does greedy decoding fall into loops?** Once a phrase is in the context, the model assigns it a higher probability the next time (the paper shows the probability of a repeated phrase rising with each repetition). Greedy always takes the top token, so it never escapes this self-reinforcing loop.
2. **Why does top-p adapt better than a fixed top-k?** The shape of the distribution changes every step. When the model is confident, k=40 still lets in 39 bad tokens; when it is unsure, k=40 cuts plausible ones. Top-p keeps few tokens in the first case and many in the second.
3. **What does temperature do to the shape of the softmax?** Dividing logits by t < 1 sharpens the distribution toward the top tokens (t -> 0 is greedy); t > 1 flattens it toward uniform.
