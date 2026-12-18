"""Why does Outlines allow tokens my index rejects? Hypothesis: Outlines compiles the regex
with Unicode semantics, so \\d also matches non-ASCII decimal digits (Arabic-Indic, Devanagari,
fullwidth...), and it allows byte-level tokens that start such a digit. interegular's \\d is [0-9]."""
import json
import sys
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from fsm import RegexFSM, build_index, token_strings  # noqa: E402


def bytes_to_unicode():
    """GPT-2 byte-level BPE alphabet: each byte maps to a printable character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


R = HERE / "results"
ref = json.loads((R / "outlines_allowed.json").read_text())
spec = json.loads((R / "constrained_token_paths.json").read_text())
tok = AutoTokenizer.from_pretrained(spec["model"])
fsm = RegexFSM(spec["regex"])
index, _ = build_index(fsm, token_strings(tok))
dec = {v: k for k, v in bytes_to_unicode().items()}
digits = [chr(c) for c in range(0x110000) if unicodedata.category(chr(c)) == "Nd" and not chr(c).isascii()]
prefixes = {d.encode()[:k] for d in digits for k in range(1, len(d.encode()) + 1)}
full = {d.encode() for d in digits}


def is_unicode_digits(b):
    """b = one or more non-ASCII digits, the last possibly cut mid-character."""
    while b:
        for n in (4, 3, 2):
            if b[:n] in full:
                b = b[n:]
                break
        else:
            return b in prefixes
    return True

explained = total = 0
for path, r in zip(spec["paths"], ref["paths"]):
    st = fsm.initial
    for t, allowed in zip(path, r["steps"]):
        for i in set(allowed) - {ref["eos"]} - set(index[st]):
            b = bytes(dec[c] for c in tok.convert_ids_to_tokens(i))
            total += 1
            explained += is_unicode_digits(b.lstrip(b" "))
        st = index[st][t]
line = (f"{explained}/{total} (step, token) cases that only Outlines allows are non-ASCII Unicode decimal digits "
        f"or their first bytes (optionally after a space): Outlines' \\d is Unicode, interegular's is [0-9].")
with open(R / "outlines_check.txt", "a") as f:
    f.write(line + "\n")
print(line)
