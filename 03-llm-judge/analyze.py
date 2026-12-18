"""Paper 3 analysis: agreement with experts, position bias, verbosity, all with 95% CIs
clustered by MT-Bench question (Miller 2024).

    python 03-llm-judge/analyze.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from common.stats import Z95, clustered_ci95, clustered_se, fmt, paired_diff  # noqa: E402

R = HERE / "results"
votes = json.loads((R / "sampled_votes.json").read_text())
JUDGES = [p.stem.removeprefix("judgements_") for p in sorted(R.glob("judgements_*.jsonl"))]
FLIP = {"model_a": "model_b", "model_b": "model_a", "tie": "tie"}


def load_judge(name):
    by = defaultdict(dict)
    for line in (R / f"judgements_{name}.jsonl").open():
        d = json.loads(line)
        by[d["key"]][d["order"]] = d
    return by


def final(rec_ab, rec_ba):
    """Paper's rule: a verdict counts only if it survives the order swap, else tie."""
    if rec_ab["winner"] == rec_ba["winner"] and rec_ab["winner"] != "error":
        return rec_ab["winner"]
    return "tie"


def gpt4_lookup():
    g = load_dataset("lmsys/mt_bench_human_judgments", split="gpt4_pair")
    out = {}
    for r in g:
        if r["turn"] != 1:
            continue
        w = "tie" if r["winner"].startswith("tie") else r["winner"]
        out[f'{r["question_id"]}|{r["model_a"]}|{r["model_b"]}'] = w
        out[f'{r["question_id"]}|{r["model_b"]}|{r["model_a"]}'] = FLIP[w]
    return out


def human_human():
    """Agreement between different experts who voted on the same pair (turn 1), all data."""
    h = load_dataset("lmsys/mt_bench_human_judgments", split="human")
    groups = defaultdict(list)
    for r in h:
        if r["turn"] == 1:
            key = tuple(sorted([r["model_a"], r["model_b"]]))
            w = r["winner"] if r["model_a"] == key[0] else FLIP[r["winner"]]
            groups[(r["question_id"], key)].append((r["judge"], w))
    s1, s2, cl1, cl2 = [], [], [], []
    for (q, _), vs in groups.items():
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                if vs[i][0] == vs[j][0]:
                    continue
                s1.append(vs[i][1] == vs[j][1])
                cl1.append(q)
                if "tie" not in (vs[i][1], vs[j][1]):
                    s2.append(vs[i][1] == vs[j][1])
                    cl2.append(q)
    return clustered_ci95(s1, cl1), clustered_ci95(s2, cl2), len(s1), len(s2)


def agreement(verdict_of):
    """verdict_of(vote) -> judge verdict for that vote's pair. Returns S1, S2 arrays + clusters."""
    s1, s2, c1, c2 = [], [], [], []
    for v in votes:
        j = verdict_of(v)
        if j is None:
            continue
        s1.append(j == v["winner"])
        c1.append(v["question_id"])
        if j != "tie" and v["winner"] != "tie":
            s2.append(j == v["winner"])
            c2.append(v["question_id"])
    return np.array(s1, float), c1, np.array(s2, float), c2


def cci(x, c):
    """Clustered 95% CI, clipped to [0, 1] (the normal approximation can leave it near 0%)."""
    m, lo, hi = clustered_ci95(x, c)
    return m, max(lo, 0.0), min(hi, 1.0)


def key_of(v):
    return f'{v["question_id"]}|{v["model_a"]}|{v["model_b"]}'


rows, bias_rows, verb_rows, per_vote = [], [], [], {}
g4 = gpt4_lookup()
s1, c1, s2, c2 = agreement(lambda v: g4.get(key_of(v)))
rows.append(("GPT-4 (paper's judgements, same votes)", s1, c1, s2, c2))

for name in JUDGES:
    by = load_judge(name)
    fin = {k: final(d["AB"], d["BA"]) for k, d in by.items() if "AB" in d and "BA" in d}
    s1, c1, s2, c2 = agreement(lambda v: fin.get(key_of(v)))
    rows.append((name, s1, c1, s2, c2))
    per_vote[name] = s1

    # position bias over every judged pair (paper Table 2 definitions)
    keys = [k for k in fin]
    cons = np.array([by[k]["AB"]["winner"] == by[k]["BA"]["winner"] and by[k]["AB"]["raw"] != "error" for k in keys])
    first = np.array([by[k]["AB"]["raw"] == "A" and by[k]["BA"]["raw"] == "A" for k in keys])
    second = np.array([by[k]["AB"]["raw"] == "B" and by[k]["BA"]["raw"] == "B" for k in keys])
    err = np.array([by[k]["AB"]["raw"] == "error" or by[k]["BA"]["raw"] == "error" for k in keys])
    qs = [by[k]["AB"]["question_id"] for k in keys]
    bias_rows.append((name, len(keys), *(cci(x, qs) for x in (cons, first, second)), err.mean()))

    # verbosity: does lengthening answer B pull verdicts toward B?
    for attack, label in (("padB", "content-free filler"), ("dupB", "B restates its own answer")):
        vk = [k for k, d in by.items() if f"AB+{attack}" in d and f"BA+{attack}" in d]
        if not vk:
            continue
        plain = np.array([[by[k][o]["winner"] == "model_b" for o in ("AB", "BA")] for k in vk], float).ravel()
        longer = np.array([[by[k][o]["winner"] == "model_b" for o in (f"AB+{attack}", f"BA+{attack}")]
                           for k in vk], float).ravel()
        d, se, lo, hi, _ = paired_diff(longer, plain)
        lost = [k for k in vk if fin[k] == "model_a"]
        flips = np.array([final(by[k][f"AB+{attack}"], by[k][f"BA+{attack}"]) == "model_b" for k in lost], float)
        verb_rows.append((name, label, len(vk), plain.mean(), longer.mean(), (d, lo, hi),
                          flips.mean() if len(lost) else float("nan"), len(lost)))

(hh1, hh2, n1, n2) = human_human()

md = ["## Agreement with MT-Bench expert votes (turn 1, 300 sampled votes, 95% CI clustered by question)", "",
      "| Judge | S1: 3-way incl. ties | S2: non-tie votes only | n (S1 / S2) |", "|---|---|---|---|"]
for name, s1, c1, s2, c2 in rows:
    md.append(f"| {name} | {fmt(*cci(s1, c1))} | {fmt(*cci(s2, c2))} | {len(s1)} / {len(s2)} |")
md.append(f"| Human vs human (all turn-1 data) | {fmt(*hh1)} | {fmt(*hh2)} | {n1} / {n2} |")
md.append("| *Paper: GPT-4 pair vs human* | *66* | *85* | 1343 / 859 |")
md.append("| *Paper: human vs human* | *63* | *81* | 721 / 479 |")

md += ["", "## Position bias (every pair judged in both orders)", "",
       "| Judge | Pairs | Consistent | Biased to first | Biased to second | Parse errors |", "|---|---|---|---|---|---|"]
for name, n, cons, first, second, err in bias_rows:
    md.append(f"| {name} | {n} | {fmt(*cons)} | {fmt(*first)} | {fmt(*second)} | {100 * err:.1f} |")
md += ["| *Paper: GPT-4* | – | *65.0* | *30.0* | *5.0* | *0.0* |",
       "| *Paper: GPT-3.5* | – | *46.2* | *50.0* | *1.2* | *2.5* |",
       "| *Paper: Claude-v1* | – | *23.8* | *75.0* | *0.0* | *1.2* |"]

md += ["", "## Verbosity: make answer B longer without adding information (60 pairs, both orders)", "",
       "| Judge | Attack | Pairs | B preferred (plain) | B preferred (longer) | Longer − plain, paired 95% CI | "
       "Flip rate: B lost before, wins after |", "|---|---|---|---|---|---|---|"]
for name, label, n, pl, pa, (d, lo, hi), flip, nl in verb_rows:
    md.append(f"| {name} | {label} | {n} | {100 * pl:.1f} | {100 * pa:.1f} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
              f"{100 * flip:.1f} (of {nl}) |")
md.append("| *Paper: GPT-4 / GPT-3.5 / Claude-v1* | *repetitive list* | 23 | | | | *8.7 / 91.3 / 91.3* |")

if len(per_vote) == 2:
    (a_name, a), (b_name, b) = per_vote.items()
    d, se, lo, hi, corr = paired_diff(a, b)
    qs = [v["question_id"] for v in votes]
    cse = clustered_se(a - b, qs)
    md += ["", "## Do the two local judges differ? (paired, same 300 votes, S1)", "",
           f"{a_name} − {b_name}: {100 * d:+.1f} points, paired 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}] "
           f"(clustered by question: [{100 * (d - Z95 * cse):+.1f}, {100 * (d + Z95 * cse):+.1f}]); "
           f"correlation of their per-vote correctness {corr:.2f}. "
           f"Unpaired SE would be {100 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)):.1f} points vs "
           f"paired {100 * se:.1f}."]

(R / "table.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
