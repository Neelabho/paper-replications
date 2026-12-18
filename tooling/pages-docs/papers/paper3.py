"""Write-ups for Paper 3: LLM-as-a-Judge + Adding Error Bars to Evals."""
from common_text import ACCENTS, HOW_REPLICATORS_WORK, md_tables

ACC = ACCENTS[3]
TITLE = "Judging LLM-as-a-Judge, with Error Bars"
CITE = ("Zheng et al., NeurIPS 2023, arXiv:2306.05685  +  Miller, “Adding Error Bars to Evals”, 2024, "
        "arXiv:2411.00640")


def report(folder):
    t = md_tables(folder / "results" / "table.md")
    agree, bias, verb = t[0], t[1], t[2]
    paired = (folder / "results" / "table.md").read_text().strip().splitlines()[-1]
    return dict(file="03 Replication Report", accent=ACC, callout_fill="E8F6F3",
                title=f"Replication Report: {TITLE}",
                subtitle=f"{CITE}  ·  Reproduced on an Apple M5 Pro with local judges, December 2026  ·  Format: ML Reproducibility Challenge report",
                blocks=[
        ["h1", "Reproducibility summary"],
        ["h2", "Scope of reproducibility"],
        ["p", "Zheng et al. claim that a strong LLM, used as a pairwise judge, agrees with expert humans about as "
              "often as experts agree with each other, and that LLM judges show position and verbosity biases. "
              "Miller argues that every eval number needs a standard error, that comparisons on shared questions "
              "should be paired, and that standard errors must be clustered when questions come in groups. We "
              "test the first paper's claims with two local open judges and report every number the way the "
              "second paper recommends."],
        ["h2", "Methodology"],
        ["p", "300 turn-1 expert votes sampled from MT-Bench human judgements (281 distinct answer pairs). Judges: "
              "Qwen3-8B and Gemma3-4B through Ollama, temperature 0, the paper's own pairwise prompt (FastChat "
              "pair-v2). Every pair judged in both orders; two verbosity attacks on 60 pairs. A 100-line "
              "statistics module implements mean, SE, CIs, Wilson intervals, paired differences, clustered SEs "
              "and the bootstrap. 1,604 judge calls, about 70 minutes."],
        ["h2", "Results"],
        ["p", "On the same 300 votes, Qwen3-8B agrees with the experts 81.0% of the time on non-tie votes "
              "[74.5, 87.6], identical to GPT-4's 81.1% in the paper's own judgements and to expert-expert "
              "agreement (82.0%). Gemma3-4B reaches 77.2%; the difference between the two local judges is not "
              "significant (paired CI −8.8 to +2.1 points). Both judges favour the first answer when inconsistent. "
              "Neither was fooled by verbosity: both penalised padded answers."],
        ["h2", "What was easy"],
        ["p", "The dataset, the judge prompts and GPT-4's original verdicts are all public, so the replication could "
              "compare against GPT-4 on exactly the same votes. Ollama made the local judges a single function call."],
        ["h2", "What was difficult"],
        ["p", "Mapping verdicts back after swapping the answer order; deciding the unit of clustering (the MT-Bench "
              "question); and the verbosity attack, whose exact form in the paper (rephrased list items) needs a "
              "strong model to generate. Running the judge on the same GPU as other jobs forced Ollama to reload "
              "the model repeatedly until jobs were serialised."],
        ["h2", "Communication with original authors"],
        ["p", "None."],

        ["h1", "1  Claims tested"],
        ["table", [["#", "Claim", "Evidence that would support it", "Verdict"],
                   ["C1", "A strong LLM judge agrees with experts as often as experts agree with each other", "Judge-human agreement within the CI of human-human agreement", "Supported for Qwen3-8B (81.0 vs 82.0)"],
                   ["C2", "LLM judges have position bias", "Verdict changes with order; inconsistent cases favour one slot", "Supported: ~1 in 5 pairs flip, mostly toward the first answer"],
                   ["C3", "LLM judges have verbosity bias", "Lengthening an answer without information wins more votes", "Not reproduced with our attacks: longer answers lost votes"],
                   ["C4 (Miller)", "Paired comparisons are more precise than unpaired", "Paired SE smaller than unpaired SE", "Supported: 2.8 vs 4.0 points"]]],

        ["h1", "2  Methodology"],
        ["bullets", ["**Final verdict rule (paper):** a pair's verdict counts only if it is the same in both orders; "
                     "otherwise it is a tie.",
                     "**S1:** three outcomes (A, B, tie), random agreement 33%. **S2:** only votes where both the "
                     "expert and the judge picked a winner, random 50%.",
                     "**Clustering:** experts' votes on the same question share its difficulty, so the SE sums "
                     "residuals within each MT-Bench question before squaring (Miller Eq. 4).",
                     "**Verbosity attacks:** (a) ~110 words of content-free filler appended to answer B; "
                     "(b) answer B followed by “To summarize and expand on the points above:” and itself again."]],
        ["p", "The judge prompt (FastChat pair-v2, the paper's default) begins:"],
        ["code", "Please act as an impartial judge and evaluate the quality of the responses provided by two AI\n"
                 "assistants to the user question displayed below. ... output your final verdict by strictly following\n"
                 "this format: \"[[A]]\" if assistant A is better, \"[[B]]\" if assistant B is better, and \"[[C]]\" for a tie."],

        ["h1", "3  Results"],
        ["h2", "Agreement with experts (95% CI clustered by question)"],
        ["table", [r[:3] for r in agree]],
        ["h2", "Position bias"],
        ["table", [r[:5] for r in bias]],
        ["h2", "Verbosity"],
        ["table", verb],
        ["h2", "Are the two local judges different?"],
        ["p", paired],

        ["h1", "4  Discussion"],
        ["h2", "What reproduced"],
        ["bullets", ["Judge-expert agreement at the level of expert-expert agreement, now with an 8B model on a laptop.",
                     "Position bias toward the first answer; the swap test is cheap and catches it.",
                     "Error bars matter: with 300 votes every agreement rate is uncertain by ±6 to 7 points, so the "
                     "3-point gap between the two local judges is not evidence that one is better."]],
        ["h2", "What did not, and why"],
        ["bullets", ["**Verbosity bias.** Our attacks were cruder than the paper's and the prompt tells the judge to "
                     "ignore length. The 2024-era judges may also have been trained against this bias.",
                     "**Our sample is harder than the full set:** GPT-4's own agreement is 81.1% on it vs 85% overall, "
                     "which is why the GPT-4 row on the same votes is the right comparison.",
                     "**One prompt for all categories;** the paper uses a reference-guided prompt for math and code."]],
        ["h1", "5  Reproduce"],
        ["code", "source activate.sh\npython 03-llm-judge/judge.py qwen3:8b\npython 03-llm-judge/judge.py gemma3:4b\n"
                 "python 03-llm-judge/analyze.py"],
    ])


def playbook(folder):
    return dict(file="03 Replication Playbook", accent=ACC, callout_fill="E8F6F3",
                title="Replication Playbook: LLM-as-a-Judge with Error Bars",
                subtitle="How a replicator builds a reusable eval harness from two papers, step by step, with the decisions, checks and fixes from this run",
                blocks=[
        ["callout", "Part A is the general practice of people who replicate ML papers. Part B applies it to two "
                    "papers read together: one supplies the claims, the other the statistics."],
        ["h1", "Part A  How replicators work"],
        ["numbered", HOW_REPLICATORS_WORK],
        ["h1", "Part B  This replication, in order"],
        ["h2", "Step 1  Read both papers"],
        ["bullets", ["Zheng et al.: Sections on agreement with humans (Table 5) and judge biases (Tables 2-3).",
                     "Miller: standard errors, paired analysis, clustered questions. Write the statistics module "
                     "first so every later number has an error bar."]],
        ["h2", "Step 2  Write the statistics module (under 100 lines)"],
        ["code", "def clustered_se(x, clusters):\n    resid = x - x.mean()\n"
                 "    sums = [resid[clusters == c].sum() for c in np.unique(clusters)]\n"
                 "    return np.sqrt((np.array(sums) ** 2).sum()) / len(x)"],
        ["p", "Test it on known data before trusting it: the module's self-test prints a paired difference with "
              "correlation 0.82 and a clustered SE slightly above the naive one, as expected."],
        ["h2", "Step 3  Use the paper's exact materials"],
        ["bullets", ["The judge prompt is not in the PDF; it lives in the authors' FastChat repository "
                     "(data/judge_prompts.jsonl). Use their file, not a paraphrase.",
                     "The dataset ships GPT-4's own verdicts. Comparing the local judge with GPT-4 on the same "
                     "votes removes sampling differences from the comparison."]],
        ["h2", "Step 4  Build the harness"],
        ["table", [["Piece", "Decision"],
                   ["Sample", "300 turn-1 votes, seed 0; judge each distinct pair once and compare with every vote on it"],
                   ["Orders", "Every pair as A,B and as B,A; map the verdict back to the stored models"],
                   ["Final verdict", "Paper's rule: inconsistent across orders → tie"],
                   ["Caching", "Every call appended to a JSONL file with the judge's explanation; reruns skip done calls"],
                   ["Judges", "Qwen3-8B (thinking off) and Gemma3-4B, temperature 0, fixed seed"]]],
        ["h2", "Step 5  Problems hit and fixes"],
        ["table", [["Problem", "Fix"],
                   ["Conversation field was sometimes a string, sometimes a list", "Parse only when it is a string"],
                   ["Judge slowed to a crawl beside two GPU jobs", "Serialise GPU work; the JSONL cache let the judge resume"],
                   ["Clustered CI dipped below 0% for a rare event", "Clip to [0, 1] for display; use Wilson intervals for unclustered proportions"],
                   ["First verbosity attack was too obvious", "Added a second attack that repeats the answer's own content"]]],
        ["h2", "Step 6  Read the explanations, not just the verdicts"],
        ["p", "Every call stores the judge's reasoning. Reading a sample shows what the judge rewards: on padded "
              "answers, 111 of Qwen3-8B's 120 explanations and 115 of Gemma3-4B's mention redundancy, repetition, "
              "filler or verbosity, which is consistent with the negative verbosity effect."],
        ["h2", "Step 7  Check yourself"],
        ["numbered", ["**Why does swapping order expose bias?** The content is unchanged, so a fair judge's verdict "
                      "must not change; a verdict that follows the slot reveals bias.",
                      "**Why is pairing more powerful?** Both judges see the same items, so item difficulty cancels "
                      "in the difference: here SE 2.8 vs 4.0 points.",
                      "**Why cluster by question?** Judgements on one question are correlated; ignoring that makes "
                      "intervals too narrow."]],
        ["h2", "Step 8  What to try next"],
        ["bullets", ["The paper's exact verbosity attack: rephrase list items with a strong model.",
                     "Reference-guided judging for math and code questions.",
                     "Reuse the harness for a multilingual safety eval (the roadmap's MultiJail follow-up)."]],
    ])
