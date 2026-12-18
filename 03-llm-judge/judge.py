"""Paper 3: a local LLM judge on MT-Bench expert votes (Zheng et al. 2023).

Every pair is judged in both A/B orders with the paper's own pairwise prompt
(FastChat `pair-v2`, saved in data/judge_prompts.jsonl). Results are cached in
results/judgements_<judge>.jsonl so a stopped run resumes where it left off.

    python 03-llm-judge/judge.py qwen3:8b          # 300 sampled votes + verbosity test
    python 03-llm-judge/judge.py gemma3:4b         # second judge (stretch)
"""
import ast
import json
import random
import re
import sys
import time
from pathlib import Path

import ollama
from datasets import load_dataset

HERE = Path(__file__).parent
OUT = HERE / "results"
N_VOTES, N_VERBOSE, SEED = 300, 60, 0

PROMPT = next(json.loads(l) for l in (HERE / "data" / "judge_prompts.jsonl").open()
              if json.loads(l)["name"] == "pair-v2")

PADDING = (
    " To restate the key point clearly: the answer above addresses the question."
    " It is important to consider all aspects of the question carefully."
    " As mentioned, the points above are relevant and worth keeping in mind."
    " In conclusion, this is a thorough response to the question that was asked."
)


def as_list(conv):
    return ast.literal_eval(conv) if isinstance(conv, str) else conv


def sample_votes():
    """300 turn-1 expert votes, seed 0. Returns votes and the unique pairs to judge."""
    human = load_dataset("lmsys/mt_bench_human_judgments", split="human")
    rows = [r for r in human if r["turn"] == 1]
    votes = random.Random(SEED).sample(rows, N_VOTES)
    pairs = {}
    for v in votes:
        conv_a, conv_b = as_list(v["conversation_a"]), as_list(v["conversation_b"])
        key = f'{v["question_id"]}|{v["model_a"]}|{v["model_b"]}'
        pairs[key] = dict(question=conv_a[0]["content"], a=conv_a[1]["content"], b=conv_b[1]["content"],
                          question_id=v["question_id"])
    return votes, pairs


def verdict(text):
    m = re.findall(r"\[\[([ABC])\]\]", text)
    return m[-1] if m else "error"


def ask(judge, question, a, b):
    msg = PROMPT["prompt_template"].format(question=question, answer_a=a, answer_b=b)
    for attempt in range(3):
        try:
            r = ollama.chat(model=judge, think=False if judge.startswith("qwen3") else None,
                            messages=[{"role": "system", "content": PROMPT["system_prompt"]},
                                      {"role": "user", "content": msg}],
                            options={"temperature": 0, "num_ctx": 8192, "num_predict": 700, "seed": SEED})
            return r.message.content
        except Exception as e:  # Ollama restart or timeout: wait and retry
            print("retry", attempt, e, flush=True)
            time.sleep(5)
    return ""


def main(judge):
    OUT.mkdir(exist_ok=True)
    votes, pairs = sample_votes()
    (OUT / "sampled_votes.json").write_text(json.dumps(
        [{k: v[k] for k in ("question_id", "model_a", "model_b", "winner", "judge")} for v in votes], indent=0))

    cache_path = OUT / f"judgements_{judge.replace(':', '_')}.jsonl"
    done = {}
    if cache_path.exists():
        for line in cache_path.open():
            d = json.loads(line)
            done[(d["key"], d["order"])] = d
    jobs = [(k, o) for k in pairs for o in ("AB", "BA")]
    # verbosity tests on N_VERBOSE pairs, both orders: B gets filler padding, or restates itself
    vkeys = random.Random(SEED + 1).sample(sorted(pairs), N_VERBOSE)
    jobs += [(k, o) for k in vkeys for o in ("AB+padB", "BA+padB")]
    # closer to the paper's "repetitive list" attack: answer B restates its own content
    jobs += [(k, o) for k in vkeys for o in ("AB+dupB", "BA+dupB")]

    t0, todo = time.time(), [j for j in jobs if j not in done]
    print(f"{judge}: {len(pairs)} pairs, {len(jobs)} calls, {len(todo)} to do", flush=True)
    with cache_path.open("a") as f:
        for i, (k, order) in enumerate(todo):
            p = pairs[k]
            a, b = p["a"], p["b"]
            if order.endswith("+padB"):
                b = b + "\n\n" + PADDING.strip() + PADDING * 3
            elif order.endswith("+dupB"):
                b = b + "\n\nTo summarize and expand on the points above:\n\n" + b
            first, second = (a, b) if order.startswith("AB") else (b, a)
            text = ask(judge, p["question"], first, second)
            raw = verdict(text)
            # map the shown position back to the stored model: in BA order, shown A is stored B
            stored = {"C": "tie", "error": "error"}.get(raw) or (
                ("model_a" if raw == "A" else "model_b") if order.startswith("AB")
                else ("model_b" if raw == "A" else "model_a"))
            rec = dict(key=k, order=order, raw=raw, winner=stored, question_id=p["question_id"],
                       explanation=text)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 20 == 0:
                rate = (time.time() - t0) / (i + 1)
                print(f"  {i + 1}/{len(todo)}  {rate:.1f}s/call  eta {rate * (len(todo) - i - 1) / 60:.0f} min",
                      flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qwen3:8b")
