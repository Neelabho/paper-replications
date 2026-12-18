"""Write-ups for Paper 2: prompt format sensitivity."""
import json

from common_text import ACCENTS, HOW_REPLICATORS_WORK, md_tables

ACC = ACCENTS[2]
TITLE = "Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design"
CITE = "Sclar, Choi, Tsvetkov and Suhr. ICLR 2024. arXiv:2310.11324"


def report(folder):
    r = folder / "results"
    s = json.loads((r / "summary.json").read_text())
    tables = md_tables(r / "table.md")
    spread = [[c for k, c in enumerate(row) if k != 7] for row in tables[0]]   # drop the post-hoc paired CI
    ag = s["Qwen/Qwen3-0.6B|AG News"]
    return dict(file="02 Replication Report", accent=ACC, callout_fill="FDF0E6",
                title=f"Replication Report: {TITLE}",
                subtitle=f"{CITE}  ·  Reproduced on an Apple M5 Pro, December 2026  ·  Format: ML Reproducibility Challenge report",
                blocks=[
        ["h1", "Reproducibility summary"],
        ["h2", "Scope of reproducibility"],
        ["p", "The paper claims that (1) few-shot accuracy changes by many points when only meaning-preserving "
              "formatting changes (separators, casing, spacing), up to 76 points for LLaMA-2-13B; and (2) which "
              "format works best only weakly correlates between models. We test both with two small open models."],
        ["h2", "Methodology"],
        ["p", "A format grammar written from scratch (3 casings × 7 separators × 5 field joins × 3 example joins = "
              "315 formats; 24 sampled with a fixed seed, including a natural default). Three classification tasks "
              "(SST-2, BoolQ, AG News), 200 test examples each, fixed demonstrations. Qwen3-0.6B and Qwen3-1.7B "
              "score each label by the log-probability of its token after the answer separator. 28,800 scored "
              "prompts in total, about 25 minutes on one laptop GPU."],
        ["h2", "Results"],
        ["p", f"Claim 1 reproduces for Qwen3-0.6B: spreads of 22 to 53 points, each above the spread that sampling "
              f"noise alone would produce. On AG News one format scores {100 * ag['min']:.1f}% (below guessing "
              f"among four classes) and another {100 * ag['max']:.1f}%. For Qwen3-1.7B spreads are 12 to 17 points, "
              "at the noise level. Claim 2 reproduces: rank correlations of format accuracy between the two models "
              "are −0.42, −0.14 and +0.23, and the best format never coincides."],
        ["h2", "What was easy"],
        ["p", "Log-probability scoring needs one forward pass per prompt and no output parsing. Public datasets and "
              "models; no gated access."],
        ["h2", "What was difficult"],
        ["p", "Tokenisation at the boundary: a trailing space in the prompt must move onto the label so that "
              "“ positive” stays a single token. Memory: returning logits for every position of 600-token BoolQ "
              "prompts held 11 GB; asking the model for the last position only fixed it. Deciding whether a spread "
              "is real needed a noise baseline, because the maximum minus the minimum of 24 noisy numbers is large "
              "even when all formats are equal."],
        ["h2", "Communication with original authors"],
        ["p", "None."],

        ["h1", "1  Claims tested"],
        ["table", [["#", "Claim", "Evidence that would support it", "Verdict"],
                   ["C1", "Formatting alone causes large accuracy spreads", "Spread clearly above the noise-only spread", "Supported for 0.6B on all 3 tasks; not for 1.7B"],
                   ["C2", "Format performance weakly correlates between models", "Rank correlation near 0, different best formats", "Supported (ρ from −0.42 to +0.23)"],
                   ["C3", "A single default prompt can mislead", "Default format far from the best", "Supported: default is never the best format"]]],

        ["h1", "2  Methodology"],
        ["table", [["Setting", "Paper", "This replication"],
                   ["Models", "LLaMA-2 7B/13B/70B, Falcon-7B, GPT-3.5", "Qwen3-0.6B, Qwen3-1.7B (fp16, MPS)"],
                   ["Tasks", "53 Super-NaturalInstructions tasks", "SST-2, BoolQ, AG News"],
                   ["Formats", "Grammar incl. descriptors and enumerations; 10-320 sampled", "Casing, separator, field and example spacing; 24 sampled"],
                   ["Examples per format", "Up to 1,000", "200"],
                   ["Scoring", "Probability ranking or exact match", "Log-probability of the label token"]]],
        ["p", "Example of two equivalent formats for the same SST-2 query:"],
        ["code", "Review: dull , lifeless , and amateurishly assembled .\nSentiment:"],
        ["code", "REVIEW::\ndull , lifeless , and amateurishly assembled . SENTIMENT::\n"],

        ["h1", "3  Results"],
        ["p", "Accuracy in %, 24 formats × 200 examples. Noise-only spread: 95th percentile of max − min for 24 "
              "equally good formats (binomial simulation, conservative)."],
        ["table", spread],
        ["image", str(r / "accuracy_by_format.png"), 6.5, "Figure 1. Each dot is one format; the star is the default format; the bar is the median."],
        ["h2", "Do models agree on the best format?"],
        ["table", tables[1]],

        ["h1", "4  Discussion"],
        ["h2", "What reproduced"],
        ["bullets", ["Large spreads from formatting alone, up to 53 points (paper: up to 76).",
                     "Weak or negative correlation of format rankings between models.",
                     "The natural default format is never the best one."]],
        ["h2", "What did not, and why"],
        ["bullets", ["**Qwen3-1.7B is robust to our formats.** Its spreads are within noise. The paper found large "
                     "spreads even at 70B, but on base models; ours is instruction-tuned, and our grammar is smaller.",
                     "**Fewer tasks.** Three tasks cannot estimate the paper's average spread across 53."]],
        ["h2", "Statistical note"],
        ["p", "The best and worst formats are chosen after seeing the results, so a plain confidence interval on "
              "their difference is too optimistic. The noise-only spread answers the right question: could 24 "
              "identical formats look this different by chance?"],
        ["h1", "5  Reproduce"],
        ["code", "source activate.sh\npython 02-prompt-format/run_experiment.py\npython 02-prompt-format/analyze.py"],
    ])


def playbook(folder):
    return dict(file="02 Replication Playbook", accent=ACC, callout_fill="FDF0E6",
                title="Replication Playbook: Prompt Format Sensitivity",
                subtitle="How a replicator works through Sclar et al., step by step, with the decisions, checks and fixes from this run",
                blocks=[
        ["callout", "Part A is the general practice of people who replicate ML papers. Part B applies it to this "
                    "paper in the order the work was done."],
        ["h1", "Part A  How replicators work"],
        ["numbered", HOW_REPLICATORS_WORK],
        ["h1", "Part B  This replication, in order"],
        ["h2", "Step 1  Read"],
        ["bullets", ["**Claim in one sentence:** meaning-preserving formatting changes few-shot accuracy by many "
                     "points, and the best format does not transfer between models.",
                     "**Target:** spread (max − min) per task and model; cross-model correlation of format accuracy.",
                     "**Section to read slowly:** the format grammar (what may vary while meaning stays fixed)."]],
        ["h2", "Step 2  Design the experiment before coding"],
        ["table", [["Decision", "Choice", "Reason"],
                   ["Tasks", "SST-2, BoolQ, AG News", "Short single-token labels; 2 and 4 classes; public"],
                   ["What varies", "Field-name casing, name/value separator, field spacing, example spacing", "Purely spurious features, as in the paper"],
                   ["What is fixed", "Instruction, demonstrations, test examples, label words, seed", "So any accuracy change is caused by format"],
                   ["Scoring", "Log-probability of each label token", "No parser that could itself depend on format"],
                   ["Sample size", "200 examples × 24 formats", "Roadmap budget; noise baseline tells us what it buys"]]],
        ["h2", "Step 3  Write the core"],
        ["p", "A format is four choices; a prompt is the instruction, the demonstrations and the query rendered "
              "with them, ending right after the answer separator."],
        ["code", "@dataclass(frozen=True)\nclass Format:\n    casing: str; sep: str; field_join: str; example_join: str\n\n"
                 "    def field(self, key, value):\n        return f\"{CASINGS[self.casing](key)}{self.sep}{value}\""],
        ["p", "Scoring moves trailing spaces from the prompt to the label and reads one logit row:"],
        ["code", "core = prompt.rstrip(' ')\npad = prompt[len(core):]\nlabel_ids = [tok(pad + lab).input_ids[0] for lab in labels]\n"
                 "logp = log_softmax(model(core, logits_to_keep=1).logits[:, -1])[label_ids]"],
        ["h2", "Step 4  Sanity checks"],
        ["bullets", ["Print the same query in several formats and read them (Report, Section 2).",
                     "Assert every label maps to a distinct first token.",
                     "Quick mode (2 formats, 20 examples) in 30 seconds before the full run."]],
        ["h2", "Step 5  Problems hit and fixes"],
        ["table", [["Problem", "Symptom", "Fix"],
                   ["BoolQ demo picker assumed rows 0 and 1 had different answers", "Assertion failed", "Pick the first False and first True example"],
                   ["Full-sequence logits for long prompts", "Process at 11 GB, machine swapping", "logits_to_keep=1 and periodic MPS cache release"],
                   ["Several GPU jobs at once", "All of them stalled", "Run model jobs one at a time; cache each (model, task) result to resume"]]],
        ["h2", "Step 6  Is the spread real?"],
        ["p", "The max − min of 24 noisy accuracies is large even if every format is equally good. Simulate it: "
              "draw 24 binomial accuracies at the mean accuracy with n = 200, take max − min, repeat 20,000 times, "
              "and compare the observed spread with the 95th percentile. Only spreads above that line are evidence "
              "of format sensitivity."],
        ["h2", "Step 7  Check yourself"],
        ["numbered", ["**Why log-probabilities?** Parsing free text adds a failure mode that itself depends on the "
                      "format; log-probabilities always give an answer.",
                      "**What weak cross-model correlation means for leaderboards:** a single-prompt comparison "
                      "partly measures which model likes that prompt.",
                      "**How to report:** min, median and max over sampled formats, a CI per format, and a noise "
                      "baseline for the spread."]],
        ["h2", "Step 8  What to try next"],
        ["bullets", ["Repeat with Qwen3 base checkpoints to separate model size from instruction tuning.",
                     "Add descriptor wording (Review / Text / Input) to the grammar, as in the paper.",
                     "Use the paper's FormatSpread bandit search to find the worst format with fewer evaluations."]],
    ])
