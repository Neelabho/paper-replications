# Notes: Efficient guided generation

## Pass 1: claim in one sentence

Constraining an LLM's output to a regular expression (or grammar) can be done at almost no per-token cost by compiling the pattern to a finite state machine and precomputing, for every state, which vocabulary tokens keep the match alive.

## Pass 2: what I will reproduce

The per-token cost of masking: O(N) in vocabulary size for the naive scan versus an O(1) lookup with the index (the paper's Algorithms 3 and 4), plus the one-time index build cost.

## Pass 3: details that mattered

- Tokens are multi-character strings, so "allowed" means walking the FSM through every character of the token from the current state; the token is allowed if no step falls off the machine.
- End-of-sequence may be allowed only in a final state; a final state with no outgoing tokens must stop.
- Remove dead states (no path to a final state) so the mask never leads to a dead end.
- Byte-fragment tokens (partial UTF-8) cannot match an ASCII pattern; treat them as never allowed.

## Check yourself

1. **Why tokens and not characters?** The model emits tokens like `"total` or `.50`, several characters at once, and one token can cross field boundaries. A token is valid only if the whole string can be consumed from the current state.
2. **What makes each step a lookup?** The index maps state → {token: next state}, built once per regex. At generation time the mask is `index[state]` and the next state is `index[state][token]`.
3. **Can forcing a format lower accuracy even when output is always valid?** Yes. When the model has already committed to the wrong format, the mask forces it down an unnatural path: it started a date as `"03-` and was forced to finish `"0362-03-20"`. Valid, but wrong and harder to detect.
