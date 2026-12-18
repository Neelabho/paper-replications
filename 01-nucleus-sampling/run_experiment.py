"""Paper 1 experiment: continue the same 100 WikiText prompts with every decoding
method, then score each method with the paper's metrics.

    python 01-nucleus-sampling/run_experiment.py            # everything (~30 min on M5 Pro)
    python 01-nucleus-sampling/run_experiment.py --quick    # 10 prompts, 60 tokens

Writes results/generations.json, results/table.md, results/table.json,
results/parity_check.txt and results/repetition_by_method.png.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent))
from decoding import (beam_search, generate, load, pick_greedy, pick_sample,  # noqa: E402
                      pick_top_k, pick_top_p)
from make_prompts import WORDS_PER_PROMPT, clean  # noqa: E402
from metrics import (distinct_n, ends_in_loop, repetition_rate,  # noqa: E402
                     self_bleu4, zipf_coefficient)

HERE = Path(__file__).parent
OUT = HERE / "results"
QUICK = "--quick" in sys.argv
N, MAX_NEW, BEAMS, SEED = (10, 60, 4, 0) if QUICK else (100, 200, 16, 0)

METHODS = {
    "Greedy": lambda l: pick_greedy(l),
    f"Beam, b={BEAMS}": None,                       # handled separately
    "Pure sampling": lambda l: pick_sample(l, 1.0),
    "Sampling, t=0.9": lambda l: pick_sample(l, 0.9),
    "Top-k=40": lambda l: pick_top_k(l, 40),
    "Top-k=640": lambda l: pick_top_k(l, 640),
    "Top-k=40, t=0.7": lambda l: pick_top_k(l, 40, 0.7),
    "Nucleus p=0.95": lambda l: pick_top_p(l, 0.95),
}
PAPER = {  # Holtzman et al., Table 1: perplexity, Self-BLEU4, Zipf, Repetition %
    "Human": (12.38, 0.31, 0.93, 0.28), "Greedy": (1.50, 0.50, 1.00, 73.66),
    "Beam, b=16": (1.48, 0.44, 0.94, 28.94), "Pure sampling": (22.73, 0.28, 0.93, 0.22),
    "Sampling, t=0.9": (10.25, 0.35, 0.96, 0.66), "Top-k=40": (6.88, 0.39, 0.96, 0.78),
    "Top-k=640": (13.82, 0.32, 0.96, 0.28), "Top-k=40, t=0.7": (3.48, 0.44, 1.00, 8.86),
    "Nucleus p=0.95": (13.13, 0.32, 0.95, 0.36),
}


def human_continuations(tok):
    """The real text that followed each prompt in WikiText, cut to MAX_NEW tokens."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    conts = []
    for line in ds["text"]:
        line = line.strip()
        if line.startswith("=") or len(line.split()) < 60:
            continue
        rest = " " + " ".join(clean(line).split()[WORDS_PER_PROMPT:])
        conts.append(tok(rest).input_ids[:MAX_NEW])
        if len(conts) == N:
            break
    return conts


@torch.no_grad()
def perplexity(model, tok, prompts, conts):
    """exp(mean negative log-likelihood) of the continuation tokens given the prompt."""
    nll, count = 0.0, 0
    for p, c in zip(prompts, conts):
        if not c:
            continue
        pid = tok(p).input_ids
        ids = torch.tensor([pid + c], device=model.device)
        logp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
        tgt = ids[0, 1:]
        tok_lp = logp.gather(-1, tgt[:, None]).squeeze(-1)[len(pid) - 1:]
        nll -= tok_lp.sum().item()
        count += len(c)
    return float(np.exp(nll / count))


def parity_check(model, tok, prompts):
    """Stretch goal: my top-p vs transformers' built-in top_p, same seed, CPU-free of
    sampling differences because both draw with torch.multinomial on the same probs."""
    lines, same = [], 0
    for p in prompts[:5]:
        torch.manual_seed(SEED)
        mine = generate(model, tok, [p], lambda l: pick_top_p(l, 0.95), 40)[0]
        enc = tok(p, return_tensors="pt").to(model.device)
        torch.manual_seed(SEED)
        ref = model.generate(**enc, do_sample=True, top_p=0.95, top_k=0, temperature=1.0,
                             max_new_tokens=40, pad_token_id=tok.eos_token_id)[0, enc.input_ids.size(1):].tolist()
        n_match = next((i for i, (a, b) in enumerate(zip(mine, ref)) if a != b), min(len(mine), len(ref)))
        same += mine == ref
        lines.append(f"{'IDENTICAL' if mine == ref else f'first {n_match} tokens match'}: {p[:60]!r}")
    lines.insert(0, f"{same}/5 prompts token-for-token identical to model.generate(top_p=0.95)")
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    tok, model = load()
    prompts = json.loads((HERE / "data" / "prompts.json").read_text())[:N]
    gens = {"Human": human_continuations(tok)}

    gen_dir = OUT / ("gens_quick" if QUICK else "gens")
    gen_dir.mkdir(exist_ok=True)
    for name, pick in METHODS.items():
        cached = gen_dir / f"{name.replace(' ', '_').replace(',', '').replace('=', '')}.json"
        if cached.exists():                           # resume: reuse finished methods
            gens[name] = json.loads(cached.read_text())
            continue
        t0 = time.time()
        torch.manual_seed(SEED)
        if pick is None:
            gens[name] = []
            for j, p in enumerate(prompts):
                gens[name].append(beam_search(model, tok, p, BEAMS, MAX_NEW))
                if j % 10 == 9:
                    print(f"  beam {j + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
        else:
            gens[name] = []
            for i in range(0, N, 25):                  # batches of 25 prompts
                gens[name] += generate(model, tok, prompts[i:i + 25], pick, MAX_NEW)
                torch.mps.empty_cache() if torch.backends.mps.is_available() else None
        cached.write_text(json.dumps(gens[name]))
        print(f"{name:<18} {time.time() - t0:6.1f}s", flush=True)

    rows = {}
    for name, seqs in gens.items():
        texts = [tok.decode(s) for s in seqs]
        rows[name] = {
            "perplexity": perplexity(model, tok, prompts, seqs),
            "self_bleu4": self_bleu4(seqs),
            "zipf": zipf_coefficient(seqs),
            "repetition_pct": 100 * np.mean([ends_in_loop(s) for s in seqs]),
            "rep4_rate": float(np.mean([repetition_rate(s) for s in seqs])),
            "distinct2": distinct_n(texts, 2),
            "mean_len": float(np.mean([len(s) for s in seqs])),
        }
        print(name, {k: round(v, 3) for k, v in rows[name].items()}, flush=True)

    (OUT / "generations.json").write_text(json.dumps(
        {"prompts": prompts, **{k: [tok.decode(s) for s in v] for k, v in gens.items()}},
        indent=1, ensure_ascii=False))
    (OUT / "table.json").write_text(json.dumps(rows, indent=1))

    md = ["| Method | Perplexity (paper) | Self-BLEU4 (paper) | Zipf (paper) | Repetition % (paper) "
          "| 4-gram repeat rate | Distinct-2 |", "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        pp = PAPER.get(name.replace(f"b={BEAMS}", "b=16"), ("-",) * 4)
        md.append(f"| {name} | {r['perplexity']:.2f} ({pp[0]}) | {r['self_bleu4']:.2f} ({pp[1]}) | "
                  f"{r['zipf']:.2f} ({pp[2]}) | {r['repetition_pct']:.0f} ({pp[3]}) | "
                  f"{r['rep4_rate']:.3f} | {r['distinct2']:.3f} |")
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(names, [rows[n]["repetition_pct"] for n in names], color="#c0504d")
    ax[0].set_xlabel("Generations ending in a repetition loop (%)")
    ax[1].barh(names, [rows[n]["distinct2"] for n in names], color="#4f81bd")
    ax[1].set_xlabel("Distinct-2 (higher = more varied)")
    for a in ax:
        a.invert_yaxis()
    fig.suptitle(f"GPT-2 Large, {N} WikiText prompts, up to {MAX_NEW} new tokens")
    fig.tight_layout()
    fig.savefig(OUT / "repetition_by_method.png", dpi=150)

    (OUT / "parity_check.txt").write_text(parity_check(model, tok, prompts) + "\n")
    print((OUT / "parity_check.txt").read_text())


if __name__ == "__main__":
    main()
