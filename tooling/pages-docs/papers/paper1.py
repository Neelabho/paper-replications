"""Write-ups for Paper 1: nucleus sampling."""
import json

from common_text import ACCENTS, HOW_REPLICATORS_WORK, md_table

ACC = ACCENTS[1]
TITLE = "The Curious Case of Neural Text Degeneration"
CITE = "Holtzman, Buys, Du, Forbes and Choi. ICLR 2020. arXiv:1904.09751"


def report(folder):
    r = folder / "results"
    t = json.loads((r / "table.json").read_text())
    table = md_table(r / "table.md")
    parity = (r / "parity_check.txt").read_text().splitlines()[0]
    g, b, n, h, p = t["Greedy"], t["Beam, b=16"], t["Nucleus p=0.95"], t["Human"], t["Pure sampling"]
    return dict(file="01 Replication Report", accent=ACC, callout_fill="FBEDEC",
                title=f"Replication Report: {TITLE}",
                subtitle=f"{CITE}  ·  Reproduced on an Apple M5 Pro, December 2026  ·  Format: ML Reproducibility Challenge report",
                blocks=[
        ["h1", "Reproducibility summary"],
        ["h2", "Scope of reproducibility"],
        ["p", "The paper claims that maximization-based decoding (greedy and beam search) produces bland, "
              "repetitive text; that sampling from the full distribution produces incoherent text because of the "
              "unreliable low-probability tail; and that nucleus (top-p) sampling yields text whose statistics are "
              "closest to human text. We test these claims on the paper's model, GPT-2 Large."],
        ["h2", "Methodology"],
        ["p", "Every decoding rule and the generation loop were written from scratch in PyTorch (no "
              "`model.generate`), with a batched key/value cache. We continued 100 WikiText-2 prompts with up to "
              "200 tokens using the paper's eight decoding settings, and scored each with the paper's Table 1 metrics "
              "(perplexity, Self-BLEU4, Zipf coefficient, Repetition %) plus distinct-2. Total compute: about "
              "20 minutes on one laptop GPU."],
        ["h2", "Results"],
        ["p", f"The qualitative result reproduces. Greedy decoding ends in a repetition loop in "
              f"**{g['repetition_pct']:.0f}%** of generations (paper 73.66%), beam search in "
              f"**{b['repetition_pct']:.0f}%** (paper 28.94%), nucleus sampling in **{n['repetition_pct']:.0f}%** "
              f"(paper 0.36%). Nucleus perplexity ({n['perplexity']:.1f}) is the closest of all methods to human "
              f"text ({h['perplexity']:.1f}), while pure sampling overshoots ({p['perplexity']:.1f}). Absolute values "
              "differ because our prompts are Wikipedia, not WebText, and our sample is 50 times smaller."],
        ["h2", "What was easy"],
        ["p", "The decoding rules are a few lines each, and the paper's model is public. Greedy, top-k and top-p "
              "ran in under 40 seconds per method for 100 prompts."],
        ["h2", "What was difficult"],
        ["p", "Beam search. Written naively it recomputes the whole prefix for 16 beams at every step (estimated "
              "3.5 hours); reordering a shared KV cache brought it to 13 minutes. The paper's Repetition % has no "
              "formal definition in the text; we used the Figure 9 caption (a phrase of 2+ tokens repeated 3+ times "
              "at the end). Running three GPU jobs at once on a 24 GB machine caused heavy swapping."],
        ["h2", "Communication with original authors"],
        ["p", "None. Everything needed was in the paper and the public GPT-2 weights."],

        ["h1", "1  Claims tested"],
        ["table", [["#", "Claim from the paper", "Evidence that would support it", "Verdict"],
                   ["C1", "Greedy and beam search degenerate into repetition", "High Repetition %, perplexity far below human", "Supported"],
                   ["C2", "Pure sampling is incoherent", "Perplexity well above human text", "Supported"],
                   ["C3", "A fixed top-k is a poor compromise", "k=40 too conservative (low perplexity), and t=0.7 starts to loop", "Supported"],
                   ["C4", "Nucleus sampling is closest to human text", "Perplexity, Zipf and Self-BLEU nearest the Human row", "Supported (top-k 640 is equally close)"]]],

        ["h1", "2  Methodology"],
        ["table", [["Setting", "Paper", "This replication"],
                   ["Model", "GPT-2 Large (762M)", "GPT-2 Large, float32, Apple MPS"],
                   ["Prompts", "5,000 WebText openings (1-40 tokens)", "100 WikiText-2 test openings (30 words)"],
                   ["Length", "Up to 200 tokens", "Up to 200 tokens, stop at end-of-text"],
                   ["Self-BLEU", "1,000 vs 4,999 references", "100 vs 99 references"],
                   ["Human reference", "WebText continuations", "The true WikiText continuation, cut to 200 tokens"],
                   ["Seed", "Not stated", "0 for every sampling method"]]],
        ["p", "Metric definitions used: **perplexity** is exp of the mean negative log-likelihood of the generated "
              "tokens under GPT-2 Large given the prompt; **Repetition %** is the share of generations that end with "
              "a phrase of at least 2 tokens repeated at least 3 times back to back; **Zipf coefficient** is the "
              "negated slope of log frequency against log rank; **distinct-2** is unique word bigrams over all "
              "bigrams."],

        ["h1", "3  Results"],
        ["p", "Our number first, the paper's Table 1 value in brackets."],
        ["table", table],
        ["image", str(r / "repetition_by_method.png"), 6.3, "Figure 1. Share of generations ending in a loop, and distinct-2, per method."],
        ["h2", "One prompt, four decoders"],
        ["p", "Prompt: “In 2006 Boulter starred in the play Citizenship written by Mark Ravenhill. … In”"],
        ["bullets", ["**Greedy** loops: “…In the play, Boulter plays a character named “The Man” … titled Burn / "
                     "Chatroom / Citizenship. In the play, Boulter plays a character named “The Man” who is a member of”",
                     "**Beam 16** copies the prompt verbatim and stops.",
                     "**Pure sampling** drifts: “…glancing across to Kriss August and his ecstatic exclamation of the "
                     "door…”",
                     "**Nucleus 0.95**, same random seed, is identical to pure sampling until the step where pure "
                     "sampling drew the unlikely token “Kriss”. Nucleus had cut that tail and continues “…glancing "
                     "across to acknowledge the audience…”. This single example is the paper's argument in miniature."]],

        ["h1", "4  Discussion"],
        ["h2", "What reproduced"],
        ["bullets", ["The ordering of all eight methods on perplexity and repetition.",
                     f"Greedy repetition within 6 points of the paper ({g['repetition_pct']:.0f}% vs 73.66%).",
                     "Perplexity ratios to human text: nucleus 0.91 (paper 1.06), top-k 40 0.42 (0.56), pure "
                     "sampling 1.46 (1.84)."]],
        ["h2", "What did not, and why"],
        ["bullets", ["**Absolute perplexity is higher everywhere, Human included (19.9 vs 12.4).** WikiText is out of "
                     "domain for a model trained on WebText.",
                     f"**Beam loops more often ({b['repetition_pct']:.0f}% vs 28.9%).** With 100 prompts the 95% "
                     "interval is about ±10 points, and many short WikiText openings make beam copy the prompt.",
                     "**Self-BLEU is lower for every method.** BLEU grows with the number of references; we use 99, "
                     "the paper 4,999.",
                     "**Zipf coefficients are noisy** because they are fitted on about 19,000 tokens."]],
        ["h2", "Verification of the implementation"],
        ["bullets", [f"Top-p vs `transformers` `generate(top_p=0.95, top_k=0)`, same seed: {parity}. The fifth "
                     "prompt diverged at token 14, consistent with a float-level logit difference between the "
                     "two code paths.",
                     "Beam search reproduces `generate(num_beams=4, length_penalty=0)` exactly on a test prompt."]],
        ["h1", "5  Reproduce"],
        ["code", "source activate.sh\npython 01-nucleus-sampling/run_experiment.py --quick   # 1 minute\n"
                 "python 01-nucleus-sampling/run_experiment.py           # about 20 minutes"],
    ])


def playbook(folder):
    return dict(file="01 Replication Playbook", accent=ACC, callout_fill="FBEDEC",
                title="Replication Playbook: Nucleus Sampling",
                subtitle="How a replicator works through Holtzman et al., step by step, with the decisions, checks and fixes from this run",
                blocks=[
        ["callout", "**Who this is for:** someone about to replicate a decoding paper. Part A is the general practice "
                    "people who replicate ML papers follow. Part B applies it to this paper, in the order the work "
                    "was actually done."],
        ["h1", "Part A  How replicators work"],
        ["numbered", HOW_REPLICATORS_WORK],

        ["h1", "Part B  This replication, in order"],
        ["h2", "Step 1  Read (three passes)"],
        ["bullets", ["**Pass 1 claim:** maximization decoding is repetitive, full sampling is incoherent, top-p "
                     "matches human statistics best.",
                     "**Pass 2 target:** Table 1, Section 4.1. Model GPT-2 Large, 200-token generations, four "
                     "metrics per method.",
                     "**Pass 3 details:** the definition of Repetition % is only in the Figure 9 caption; top-p must "
                     "keep the most likely token even if it alone exceeds p."]],
        ["h2", "Step 2  Environment"],
        ["bullets", ["One uv-managed Python 3.12 environment for the repo (`pyproject.toml` + `uv.lock`).",
                     "`activate.sh` points every cache (Hugging Face, uv, matplotlib) inside the project folder.",
                     "Model weights fetched once with `download_models.py paper1` (about 3 GB)."]],
        ["h2", "Step 3  Write the core yourself"],
        ["p", "The loop is: forward pass, take the last position's logits, apply a picking rule, append the token, "
              "repeat. Each rule takes a batch of logits and returns one token id per row."],
        ["code", "def top_p_filter(logits, p=0.95):\n"
                 "    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)\n"
                 "    probs = torch.softmax(sorted_logits, -1)\n"
                 "    drop_sorted = (probs.cumsum(-1) - probs) >= p   # mass BEFORE this token already >= p\n"
                 "    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)\n"
                 "    return logits.masked_fill(drop, float('-inf'))"],
        ["h2", "Step 4  Check it against a reference"],
        ["bullets", ["Seeded comparison with `model.generate(top_p=0.95, top_k=0)`: 4 of 5 prompts identical token "
                     "for token. Note `top_k=0`: the library otherwise applies top-k 50 by default.",
                     "Beam search compared with `generate(num_beams=4, length_penalty=0)`: identical."]],
        ["h2", "Step 5  Tiny run, then full run"],
        ["bullets", ["`--quick` (10 prompts, 60 tokens) runs in about a minute and exercised every metric.",
                     "Lesson from the quick run: at 60 tokens greedy rarely completes three loop cycles, so Repetition "
                     "% reads 0. The paper's 200-token length matters for this metric."]],
        ["h2", "Step 6  Problems hit and how they were fixed"],
        ["table", [["Problem", "Symptom", "Fix"],
                   ["Beam search without a cache", "Estimated 3.5 h for 100 prompts", "Run 16 beams as one batch and reorder the KV cache each step: 13 min"],
                   ["Three GPU jobs on 24 GB", "Processes stuck in uninterruptible wait, swapping", "Run model jobs one at a time; free MPS cache between batches"],
                   ["Laptop slept mid-run", "8 hours lost", "Cache each finished method to results/gens/ so runs resume; keep the machine awake"],
                   ["Importing the prompt builder rewrote data", "Side effect on import", "Moved script code under if __name__ == '__main__'"]]],
        ["h2", "Step 7  Compare and explain the gap"],
        ["p", "Put every number next to the paper's (Report, Table 3). Then explain each gap with a cause you can "
              "name: data domain (WikiText vs WebText), sample size (100 vs 5,000), reference count for Self-BLEU."],
        ["h2", "Step 8  Check yourself"],
        ["numbered", ["**Why does greedy loop?** A repeated phrase becomes more probable each time it appears, and "
                      "greedy always takes the top token, so it never leaves the loop.",
                      "**Why does top-p adapt better than top-k?** It keeps few tokens when the model is confident and "
                      "many when it is not; a fixed k is too wide in the first case and too narrow in the second.",
                      "**What does temperature do?** Dividing logits by t < 1 sharpens the softmax toward the top "
                      "token; t > 1 flattens it toward uniform."]],
        ["h2", "Step 9  What to try next"],
        ["bullets", ["Run 1,000 prompts from OpenWebText to match the paper's domain and tighten the intervals.",
                     "Add stochastic beam search, the one Table 1 row not replicated here.",
                     "Speculative decoding reuses this exact loop (see the roadmap's follow-up list)."]],
    ])
