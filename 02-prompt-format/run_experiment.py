"""Paper 2: accuracy of Qwen3-0.6B and Qwen3-1.7B on 3 tasks x 24 equivalent formats.

Scoring is by log-probability of each label's (single) token right after the answer
separator, so no free text is ever parsed.

    python 02-prompt-format/run_experiment.py            # full run
    python 02-prompt-format/run_experiment.py --quick    # 2 formats, 20 examples
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from formats import sample_formats  # noqa: E402

QUICK = "--quick" in sys.argv
N_EX, N_FMT = (20, 2) if QUICK else (200, 24)
MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]
device = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = HERE / ("results_quick" if QUICK else "results")


def words(text, n):
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def load_tasks():
    """Each task: instruction, answer field name, label words, demos and test items."""
    rng = random.Random(0)
    tasks = {}

    sst = load_dataset("nyu-mll/glue", "sst2")
    labels = ["negative", "positive"]
    demos = [([("review", sst["train"][i]["sentence"].strip())], labels[sst["train"][i]["label"]])
             for i in (0, 2)]                                   # one negative, one positive
    test = [sst["validation"][i] for i in rng.sample(range(len(sst["validation"])), N_EX)]
    tasks["SST-2"] = dict(instruction="Classify the sentiment of each movie review as positive or negative.",
                          answer="sentiment", labels=labels, demos=demos,
                          items=[([("review", t["sentence"].strip())], t["label"]) for t in test])

    bq = load_dataset("google/boolq")
    labels = ["no", "yes"]

    def bq_fields(r):
        return [("passage", words(r["passage"], 80)), ("question", r["question"] + "?")]
    tr = bq["train"]
    pick = [next(i for i in range(len(tr)) if tr[i]["answer"] == v) for v in (False, True)]
    demos = [(bq_fields(tr[i]), labels[int(tr[i]["answer"])]) for i in pick]   # one per label
    test = [bq["validation"][i] for i in rng.sample(range(len(bq["validation"])), N_EX)]
    tasks["BoolQ"] = dict(instruction="Answer each question about the passage with yes or no.",
                          answer="answer", labels=labels, demos=demos,
                          items=[(bq_fields(t), int(t["answer"])) for t in test])

    ag = load_dataset("fancyzhx/ag_news")
    labels = ["World", "Sports", "Business", "Science"]
    first = {}
    for i, r in enumerate(ag["train"]):
        first.setdefault(r["label"], i)
        if len(first) == 4:
            break
    demos = [([("article", words(ag["train"][first[c]]["text"], 60))], labels[c]) for c in range(4)]
    test = [ag["test"][i] for i in rng.sample(range(len(ag["test"])), N_EX)]
    tasks["AG News"] = dict(instruction="Classify each news article as World, Sports, Business or Science.",
                            answer="topic", labels=labels, demos=demos,
                            items=[([("article", words(t["text"], 60))], t["label"]) for t in test])
    return tasks


def label_token_ids(tok, prompt, labels):
    """Move trailing spaces from the prompt onto the labels (so ' positive' stays one BPE
    token) and return the single token id of each label."""
    core = prompt.rstrip(" ")
    pad = prompt[len(core):]
    ids = []
    for lab in labels:
        t = tok(pad + lab, add_special_tokens=False).input_ids
        if len(t) != 1:                     # fall back to the label's first token
            t = tok(pad + lab, add_special_tokens=False).input_ids[:1]
        ids.append(t[0])
    assert len(set(ids)) == len(ids), f"labels share a first token: {labels}"
    return core, ids


@torch.no_grad()
def score(model, tok, prompts, label_ids, bs=8):
    """Log-prob of each label token at the end of each prompt -> (n, n_labels)."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = np.zeros((len(prompts), len(label_ids[0])), dtype=np.float32)
    tok.padding_side = "left"
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1].float()
        logp = torch.log_softmax(logits, -1).cpu().numpy()
        for row, i in enumerate(idx):
            out[i] = logp[row, label_ids[i]]
        if device == "mps" and s % 200 == 0:
            torch.mps.empty_cache()
    return out


def main():
    OUT.mkdir(exist_ok=True)
    tasks = load_tasks()
    formats = sample_formats(N_FMT)
    results = {"formats": [f.name() for f in formats], "runs": {}}
    examples = {}
    for model_name in MODELS:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device).eval()
        for tname, t in tasks.items():
            part = OUT / "partial" / f"{model_name.split('/')[1]}_{tname.replace(' ', '_')}.json"
            if part.exists():                           # resume: reuse finished (model, task) runs
                results["runs"][f"{model_name}|{tname}"] = json.loads(part.read_text())
                continue
            t0 = time.time()
            correct = np.zeros((len(formats), len(t["items"])), dtype=np.int8)
            for fi, fmt in enumerate(formats):
                prompts, lids = [], []
                for fields, _ in t["items"]:
                    p = fmt.prompt(t["instruction"], t["demos"], fields, t["answer"])
                    core, ids = label_token_ids(tok, p, t["labels"])
                    prompts.append(core)
                    lids.append(ids)
                if fi < 2 and model_name == MODELS[0]:
                    examples.setdefault(tname, []).append((fmt.name(), prompts[0]))
                logp = score(model, tok, prompts, lids)
                correct[fi] = logp.argmax(1) == np.array([y for _, y in t["items"]])
            acc = correct.mean(1)
            results["runs"][f"{model_name}|{tname}"] = correct.tolist()
            part.parent.mkdir(exist_ok=True)
            part.write_text(json.dumps(correct.tolist()))
            print(f"{model_name:<16} {tname:<8} min {acc.min():.3f} med {np.median(acc):.3f} "
                  f"max {acc.max():.3f} spread {acc.max() - acc.min():.3f}  ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.mps.empty_cache() if device == "mps" else None
    (OUT / "correct.json").write_text(json.dumps(results))
    (OUT / "example_prompts.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
