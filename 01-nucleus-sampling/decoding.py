"""Paper 1: a hand-written decoding loop and the picking rules from Holtzman et al.

Every pick_* function gets a batch of raw next-token logits, shape (batch, vocab),
and returns one token id per row. Nothing here calls model.generate().

Run from the project folder:   python 01-nucleus-sampling/decoding.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "openai-community/gpt2-large"
device = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- picking rules
def pick_greedy(logits):
    """The id of the highest-scoring token."""
    return logits.argmax(-1)


def pick_sample(logits, temperature=1.0):
    """Divide logits by temperature, softmax, draw one id at random."""
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)


def pick_top_k(logits, k=40, temperature=1.0):
    """Keep the k highest logits, renormalize, draw one id."""
    logits = logits.float() / temperature
    kth = torch.topk(logits, k, dim=-1).values[..., -1:]          # k-th largest per row
    logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(torch.softmax(logits, -1), 1).squeeze(-1)


def top_p_filter(logits, p=0.95):
    """Nucleus: keep the smallest set of tokens whose probability mass reaches p."""
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, -1)
    # drop a token if the mass *before* it already reaches p (so the top token always stays)
    drop_sorted = (probs.cumsum(-1) - probs) >= p
    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


def pick_top_p(logits, p=0.95, temperature=1.0):
    """Sort probabilities, cumulative sum, cut at p, renormalize, draw one id."""
    logits = top_p_filter(logits.float() / temperature, p)
    return torch.multinomial(torch.softmax(logits, -1), 1).squeeze(-1)


# ------------------------------------------------------------- generation loops
@torch.no_grad()
def generate(model, tok, prompts, pick, max_new_tokens=200):
    """Batched loop: left-pad the prompts, then repeat forward pass -> last logits
    -> pick -> append, reusing the key/value cache. Returns one list of new token
    ids per prompt, cut at the first end-of-text token."""
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    ids, mask = enc.input_ids, enc.attention_mask
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
    past, logits = out.past_key_values, out.logits[:, -1]
    new = []
    done = torch.zeros(len(prompts), dtype=torch.bool, device=model.device)
    for _ in range(max_new_tokens):
        nxt = pick(logits)
        nxt = torch.where(done, torch.full_like(nxt, tok.eos_token_id), nxt)
        new.append(nxt)
        done |= nxt == tok.eos_token_id
        if done.all():
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], -1)
        pos = pos[:, -1:] + 1
        out = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos,
                    past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
    rows = torch.stack(new, 1).tolist()
    return [r[: r.index(tok.eos_token_id)] if tok.eos_token_id in r else r for r in rows]


@torch.no_grad()
def beam_search(model, tok, prompt, beams=16, max_new_tokens=200):
    """Plain beam search for one prompt: keep the `beams` highest total
    log-probability continuations, expand each by every token, keep the best again.
    The beams run as one batch with a shared key/value cache that is reordered
    every step to follow the surviving beams."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device).repeat(beams, 1)
    out = model(input_ids=ids, use_cache=True)
    past, logits = out.past_key_values, out.logits[:, -1]
    scores = torch.full((beams,), float("-inf"), device=model.device)
    scores[0] = 0.0                                   # all beams start identical: expand only one
    seqs = torch.zeros((beams, 0), dtype=torch.long, device=model.device)
    finished = []                                     # (score, new ids) ended by EOS
    for _ in range(max_new_tokens):
        logp = torch.log_softmax(logits.float(), -1)
        total = (scores[:, None] + logp).view(-1)
        top, flat = torch.topk(total, beams)
        src, tokn = flat // logp.size(-1), flat % logp.size(-1)
        seqs = torch.cat([seqs[src], tokn[:, None]], 1)
        scores = top.clone()
        eos = tokn == tok.eos_token_id
        for i in eos.nonzero().flatten().tolist():   # a finished beam leaves the search
            finished.append((top[i].item(), seqs[i, :-1].tolist()))
            scores[i] = float("-inf")
        if len(finished) >= beams or torch.isinf(scores).all():
            break
        past.reorder_cache(src)
        out = model(input_ids=tokn[:, None], past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
    if not torch.isinf(scores).all():
        finished.append((scores.max().item(), seqs[scores.argmax()].tolist()))
    return max(finished)[1]


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
    return tok, model


if __name__ == "__main__":
    tok, model = load()
    prompt = "The best way to learn machine learning is"
    ids = tok(prompt).input_ids
    print("token ids:", ids)
    print("tokens:   ", tok.convert_ids_to_tokens(ids))
    torch.manual_seed(0)
    for name, pick in [("greedy", pick_greedy), ("top-p 0.95", pick_top_p)]:
        print(f"\n[{name}]", tok.decode(generate(model, tok, [prompt], pick, 60)[0]))
    print("\n[beam 4]", tok.decode(beam_search(model, tok, prompt, 4, 40)))
