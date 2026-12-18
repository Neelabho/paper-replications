"""Paper 5 experiment: Qwen3-1.7B extracts invoice fields as flat JSON,
unconstrained vs naive-mask vs indexed-mask (greedy decoding throughout).

    python 05-guided-generation/run_experiment.py
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common.stats import fmt, wilson_ci  # noqa: E402
from fsm import RegexFSM, allowed_naive, build_index, token_strings  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
device = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = HERE / "results"
N_NAIVE = 10
MAX_NEW = 80
INVOICE_RE = (r'\{"vendor": "[A-Za-z0-9 &.,\'-]{1,40}", "date": "\d{4}-\d{2}-\d{2}", '
              r'"total": \d{1,7}\.\d{2}, "currency": "(USD|EUR|GBP|INR)"\}')
INSTRUCTION = ("Extract the vendor name, invoice date (YYYY-MM-DD), total amount due (a number with "
               "2 decimals, no symbols or commas) and ISO currency code from this invoice. Reply with "
               'only one line of JSON exactly like {"vendor": "...", "date": "YYYY-MM-DD", '
               '"total": 0.00, "currency": "USD"}.\n\nInvoice:\n')


@torch.no_grad()
def decode(model, tok, prompt_ids, mask_fn=None):
    """Greedy loop with a KV cache. mask_fn(state) -> (allowed ids tensor, {id: next state}) or None.
    Returns (token ids, seconds spent in the masking step, total seconds)."""
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    ids = torch.tensor([prompt_ids], device=device)
    out = model(input_ids=ids, use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1]
    state, new, mask_s = fsm.initial if mask_fn else None, [], 0.0
    t_start = time.perf_counter()
    for _ in range(MAX_NEW):
        if mask_fn:
            t0 = time.perf_counter()
            allowed, nxt_state = mask_fn(state)
            final = state in fsm.finals
            if final and not nxt_state:
                mask_s += time.perf_counter() - t0
                break
            masked = torch.full_like(logits, float("-inf"))
            masked[allowed] = logits[allowed]
            if final:                                    # end-of-sequence allowed only in a final state
                masked[tok.eos_token_id] = logits[tok.eos_token_id]
            mask_s += time.perf_counter() - t0
            t = int(masked.argmax())
            if t == tok.eos_token_id:
                break
            state = nxt_state[t]
        else:
            t = int(logits.argmax())
            if t in stop:
                break
        new.append(t)
        out = model(input_ids=torch.tensor([[t]], device=device), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]
    if device == "mps":
        torch.mps.synchronize()
    return new, mask_s, time.perf_counter() - t_start


def score(text, truth):
    valid = re.fullmatch(INVOICE_RE, text.strip()) is not None
    try:
        got = json.loads(text.strip())
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)          # lenient: first {...} block, if any
        try:
            got = json.loads(m.group(0)) if m else {}
        except Exception:
            got = {}
    if not isinstance(got, dict):
        got = {}
    fields = {
        "vendor": str(got.get("vendor", "")).strip().lower() == truth["vendor"].lower(),
        "date": got.get("date") == truth["date"],
        "total": isinstance(got.get("total"), (int, float)) and abs(got["total"] - truth["total"]) < 0.005,
        "currency": got.get("currency") == truth["currency"],
    }
    return valid, fields


def main():
    global fsm
    OUT.mkdir(exist_ok=True)
    if "--table-only" in sys.argv:
        prev = json.loads((OUT / "summary.json").read_text())
        return write_table(json.loads((OUT / "outputs.json").read_text()), prev["build_s"], prev["vocab_s"],
                           prev["n_states"], prev["n_entries"], 151669)
    invoices = json.loads((HERE / "data" / "invoices.json").read_text())
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()

    t0 = time.time()
    vocab = token_strings(tok)
    vocab_s = time.time() - t0
    fsm = RegexFSM(INVOICE_RE)
    index, build_s = build_index(fsm, vocab)
    n_entries = sum(len(v) for v in index.values())
    print(f"vocab {len(vocab)} tokens decoded in {vocab_s:.1f}s; FSM {len(fsm.map)} states; "
          f"index built in {build_s:.1f}s, {n_entries} (state, token) entries", flush=True)
    idx_tensors = {s: (torch.tensor(list(m), device=device, dtype=torch.long), m) for s, m in index.items()}
    live = fsm.live_states()

    def indexed(state):
        return idx_tensors[state]

    def naive(state):
        m = allowed_naive(fsm, state, vocab, live)
        return torch.tensor(list(m), device=device, dtype=torch.long), m

    rows, paths = [], []
    for inv in invoices:
        msgs = [{"role": "user", "content": INSTRUCTION + inv["text"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pids = tok(prompt).input_ids
        rec = {"id": inv["id"]}
        for name, fn in [("unconstrained", None), ("indexed", indexed)] + \
                        ([("naive", naive)] if inv["id"] < N_NAIVE else []):
            ids, mask_s, total_s = decode(model, tok, pids, fn)
            text = tok.decode(ids)
            valid, fields = score(text, inv["truth"])
            rec[name] = dict(text=text, n_tokens=len(ids), mask_ms_per_tok=1000 * mask_s / max(len(ids), 1),
                             ms_per_tok=1000 * total_s / max(len(ids), 1), valid=valid, fields=fields)
            if name == "indexed":
                paths.append(ids)
        if "naive" in rec:
            rec["naive_equals_indexed"] = rec["naive"]["text"] == rec["indexed"]["text"]
        rows.append(rec)
        if inv["id"] % 10 == 0:
            print(inv["id"], {k: (v["text"][:90] if isinstance(v, dict) else v) for k, v in rec.items() if k != "id"},
                  flush=True)

    (OUT / "outputs.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    (OUT / "constrained_token_paths.json").write_text(json.dumps(dict(regex=INVOICE_RE, model=MODEL, paths=paths)))
    write_table(rows, build_s, vocab_s, len(index), n_entries, len(vocab))


def write_table(rows, build_s, vocab_s, n_states, n_entries, n_vocab):

    md = ["| Method | n | Valid output % (95% CI) | Vendor % | Date % | Total % | Currency % | "
          "All 4 fields % | Mask ms/token | Total ms/token |", "|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for name in ["unconstrained", "naive", "indexed"]:
        rs = [r[name] for r in rows if name in r]
        valid = np.array([r["valid"] for r in rs], float)
        f = {k: np.array([r["fields"][k] for r in rs], float) for k in ["vendor", "date", "total", "currency"]}
        allf = np.prod(np.stack(list(f.values())), 0)
        tok_w = np.array([r["n_tokens"] for r in rs], float)
        mask_ms = float(np.average([r["mask_ms_per_tok"] for r in rs], weights=tok_w))
        tot_ms = float(np.average([r["ms_per_tok"] for r in rs], weights=tok_w))
        summary[name] = dict(n=len(rs), valid=wilson_ci(valid), fields={k: wilson_ci(v) for k, v in f.items()},
                             all=wilson_ci(allf), mask_ms=mask_ms, total_ms=tot_ms)
        md.append(f"| {name} | {len(rs)} | {fmt(*wilson_ci(valid))} | " +
                  " | ".join(fmt(*wilson_ci(f[k])) for k in f) + f" | {fmt(*wilson_ci(allf))} | {mask_ms:.2f} | {tot_ms:.1f} |")
    same = [r["naive_equals_indexed"] for r in rows if "naive_equals_indexed" in r]
    md += ["", f"Index build (one-time): {build_s:.1f} s for {n_states} live states x {n_vocab} tokens "
           f"({n_entries} allowed (state, token) pairs); decoding the vocabulary took {vocab_s:.1f} s. "
           f"Naive and indexed masks produced identical text on {sum(same)}/{len(same)} invoices. "
           f"Masking speed-up per token: {summary['naive']['mask_ms'] / summary['indexed']['mask_ms']:.0f}x."]
    summary.update(build_s=build_s, vocab_s=vocab_s, n_states=n_states, n_entries=n_entries,
                   naive_equals_indexed=f"{sum(same)}/{len(same)}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
