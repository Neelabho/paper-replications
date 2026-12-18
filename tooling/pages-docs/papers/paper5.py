"""Write-ups for Paper 5: efficient guided generation."""
import json

from common_text import ACCENTS, HOW_REPLICATORS_WORK, md_table

ACC = ACCENTS[5]
TITLE = "Efficient Guided Generation for Large Language Models"
CITE = "Willard and Louf, 2023. arXiv:2307.09702 (the Outlines paper)"


def report(folder):
    r = folder / "results"
    s = json.loads((r / "summary.json").read_text())
    table = md_table(r / "table.md")
    check = (r / "outlines_check.txt").read_text().splitlines()
    speed = s["naive"]["mask_ms"] / s["indexed"]["mask_ms"]
    return dict(file="05 Replication Report", accent=ACC, callout_fill="F3ECF8",
                title=f"Replication Report: {TITLE}",
                subtitle=f"{CITE}  ·  Reproduced on an Apple M5 Pro, December 2026  ·  Format: ML Reproducibility Challenge report",
                blocks=[
        ["h1", "Reproducibility summary"],
        ["h2", "Scope of reproducibility"],
        ["p", "The paper claims that output can be constrained to a regular expression at O(1) average cost per "
              "token, instead of the O(N) vocabulary scan of earlier approaches, by compiling the regex to a finite "
              "state machine (FSM) and precomputing an index from each FSM state to the tokens allowed there. We "
              "test the cost claim, the correctness of our index against the authors' own library, and what "
              "constraining does to output quality on an extraction task."],
        ["h2", "Methodology"],
        ["p", "A hand-built FSM for a date pattern, then a general regex FSM (via interegular) walked over whole "
              "token strings; a naive mask that scans the vocabulary every step; and the precomputed index. "
              "Qwen3-1.7B extracts four fields from 100 synthetic invoices as flat JSON, decoded greedily three "
              "ways. The index is cross-checked against `outlines-core` in a separate environment."],
        ["h2", "Results"],
        ["p", f"Masking cost fell from {s['naive']['mask_ms']:.1f} ms to {s['indexed']['mask_ms']:.2f} ms per token "
              f"(**{speed:,.0f}×**) for a one-time index build of {s['build_s']:.1f} s over {s['n_states']} states × "
              f"151,669 tokens. With the index, a constrained token costs the same as an unconstrained one "
              f"({s['indexed']['total_ms']:.1f} vs {s['unconstrained']['total_ms']:.1f} ms). Valid outputs rose from "
              f"{100 * s['unconstrained']['valid'][0]:.0f}% to 100%; field accuracy did not change "
              f"({100 * s['indexed']['all'][0]:.0f}% of invoices fully correct either way)."],
        ["h2", "What was easy"],
        ["p", "interegular turns a regex into an FSM in one call, and the index is a dictionary comprehension once "
              "a token-string walker exists. Building it took 7 seconds, far less than feared."],
        ["h2", "What was difficult"],
        ["p", "Getting the edge cases right: end-of-sequence only in final states, removing dead states, byte-fragment "
              "tokens, and the trailing space a tokenizer wants to attach to the next token. The comparison with "
              "Outlines first looked like a mismatch on a third of the steps; it turned out to be Unicode digits."],
        ["h2", "Communication with original authors"],
        ["p", "None. The authors' library served as the reference implementation."],

        ["h1", "1  Claims tested"],
        ["table", [["#", "Claim", "Evidence that would support it", "Verdict"],
                   ["C1", "Naive masking costs O(N) per token", "Mask time per token proportional to vocabulary scan", f"Supported: {s['naive']['mask_ms']:.0f} ms per token"],
                   ["C2", "With the index, masking is O(1) per token", "Mask time independent of vocabulary, negligible", f"Supported: {s['indexed']['mask_ms']:.2f} ms per token"],
                   ["C3", "The index is cheap to build once", "Seconds, not minutes, per regex", f"Supported: {s['build_s']:.1f} s"],
                   ["C4", "Output always matches the pattern", "100% valid", "Supported: 100 / 100"]]],

        ["h1", "2  Methodology"],
        ["p", "The pattern (flat invoice JSON):"],
        ["code", '\\{"vendor": "[A-Za-z0-9 &.,\'-]{1,40}", "date": "\\d{4}-\\d{2}-\\d{2}", '
                 '"total": \\d{1,7}\\.\\d{2}, "currency": "(USD|EUR|GBP|INR)"\\}'],
        ["bullets", ["**Data:** 100 synthetic invoices (seeded) with made-up vendors, six date styles "
                     "(“03 June 2023”, “06/03/2023”, “Jul 07 2024”…), currency symbols or codes ($, €, £, ₹, Rs.).",
                     "**Model:** Qwen3-1.7B, chat template with thinking off, greedy decoding, up to 80 tokens.",
                     "**Valid:** the whole output matches the regex. **Field accuracy:** parsed value equals the "
                     "ground truth (vendor case-insensitive, total within half a cent).",
                     "**Timing:** wall-clock per generated token; the mask time is measured separately."]],

        ["h1", "3  Results"],
        ["table", table],
        ["h2", "Cross-check against Outlines"],
        ["bullets", [check[0], "Tokens only my index allows: none.",
                     "Tokens only Outlines allows: 55 distinct byte-level tokens (fragments of multi-byte characters).",
                     check[3], check[4]]],
        ["h2", "What the constraint fixes and what it cannot"],
        ["bullets", ["All 8 invalid unconstrained outputs were format slips: 6 totals with one decimal (`2219.7`, "
                     "forced to `2219.70`, same value) and 2 dates written day-first.",
                     "On those 2 dates the model had already written `\"03-`; the mask forced four digits and "
                     "produced `\"0362-03-20\"` and `\"0120-02-20\"`. Valid JSON, nonsense value: a format constraint "
                     "can turn a visible error into a hidden one.",
                     "The other 11 date errors are content errors (due date taken for invoice date; 06/03 read as "
                     "June 3). Both currency errors are “Rs.” read as USD. No regex can fix these."]],

        ["h1", "4  Discussion"],
        ["p", "The paper's central claim holds by a wide margin: once the index exists, guided generation costs "
              "nothing extra per token. The more interesting result is about quality: the constraint guaranteed "
              "validity but did not raise accuracy, and in two cases it disguised an error. In production, "
              "validation of values (is the date plausible, does the total equal subtotal plus tax?) is still needed "
              "after constrained decoding."],
        ["p", "Nested JSON needs a context-free grammar: an FSM has no memory of how many brackets are open. "
              "Section 4 of the paper extends the index to parser states with a stack, which we did not build."],
        ["h1", "5  Reproduce"],
        ["code", "source activate.sh\npython 05-guided-generation/make_invoices.py\npython 05-guided-generation/run_experiment.py\n"
                 "(cd 05-guided-generation/outlines-check && uv sync && .venv/bin/python dump_outlines_allowed.py)\n"
                 "python 05-guided-generation/compare_outlines.py"],
    ])


def playbook(folder):
    return dict(file="05 Replication Playbook", accent=ACC, callout_fill="F3ECF8",
                title="Replication Playbook: Guided Generation",
                subtitle="How a replicator works through Willard & Louf, step by step, with the decisions, checks and fixes from this run",
                blocks=[
        ["callout", "Part A is the general practice of people who replicate ML papers. Part B applies it to this "
                    "paper, the most technical in the set, in the order the work was done."],
        ["h1", "Part A  How replicators work"],
        ["numbered", HOW_REPLICATORS_WORK],
        ["h1", "Part B  This replication, in order"],
        ["h2", "Step 1  Read sections 2 and 3 slowly"],
        ["bullets", ["**Claim:** regex-constrained generation at O(1) per token via a precomputed FSM index.",
                     "**Algorithms to implement:** Algorithm 2 (sampling with a mask), Algorithms 3-4 (find which "
                     "tokens each state accepts; build the state → tokens map).",
                     "**Key subtlety:** tokens are strings, so a token is allowed only if every character can be "
                     "consumed from the current state."]],
        ["h2", "Step 2  Warm up with a hand-built machine"],
        ["p", "A date FSM written by hand makes the idea concrete before any library is involved: state = number "
              "of characters read; positions 4 and 7 need a dash; the rest need a digit; state 10 is final."],
        ["code", "def step(self, state, ch):\n    if state >= 10: return None\n    want_dash = state in (4, 7)\n"
                 "    ok = ch == '-' if want_dash else ch.isdigit() and ch.isascii()\n    return state + 1 if ok else None"],
        ["h2", "Step 3  Generalise with interegular, then build the index"],
        ["code", "def build_index(fsm, vocab):\n    live = fsm.live_states()            # states that can still reach a final state\n"
                 "    return {s: {tid: nxt for tid, text in enumerate(vocab)\n"
                 "                if text and (nxt := fsm.walk(s, text)) in live}\n            for s in live}"],
        ["h2", "Step 4  The decoding loop with a mask"],
        ["bullets", ["Look up `index[state]`, keep those logits, set the rest to minus infinity.",
                     "Allow end-of-sequence only when the state is final; stop if a final state has no outgoing tokens.",
                     "Advance with `state = index[state][token]`."]],
        ["h2", "Step 5  Checks that build trust"],
        ["table", [["Check", "Result"],
                   ["Naive scan and index give the same text", "10 / 10 invoices identical"],
                   ["Every constrained output matches the regex", "100 / 100"],
                   ["My allowed sets vs outlines-core along 10 paths", "Never allows a token Outlines rejects"],
                   ["Explain every remaining difference", "All 7,526 are Unicode digits (Outlines' \\d is Unicode)"]]],
        ["h2", "Step 6  Isolate the reference library"],
        ["p", "`outlines-core` lives in its own environment (`outlines-check/.venv`) so it cannot change the main "
              "environment's packages. The two environments talk through a JSON file: the reference dumps its "
              "allowed sets along my token paths, and the main environment diffs them."],
        ["h2", "Step 7  Problems hit and fixes"],
        ["table", [["Problem", "Fix"],
                   ["Normal-approximation CI printed 100 [100, 100] and 90 [70, 110]", "Wilson score intervals for proportions"],
                   ["A third of steps differed from Outlines", "Traced to Unicode \\d; wrote a script that classifies every extra token"],
                   ["Byte-fragment tokens decode to U+FFFD", "Treat as never allowed for an ASCII pattern"]]],
        ["h2", "Step 8  Check yourself"],
        ["numbered", ["**Why tokens, not characters?** One token can carry several characters and cross field "
                      "boundaries; validity is decided by walking the whole token string.",
                      "**What makes a step a lookup?** The state → {token: next state} map is built once per regex.",
                      "**Can forcing a format lower accuracy?** Yes: “03-…” was forced into “0362-03-20”. Valid, "
                      "wrong, and harder to notice."]],
        ["h2", "Step 9  What to try next"],
        ["bullets", ["Constrain nested JSON with a context-free grammar (paper Section 4).",
                     "Add value checks after decoding (total = subtotal + tax; date plausible).",
                     "Let the model think first, then constrain only the final answer, to avoid early format commitment."]],
    ])
