"""Diff my index against Outlines' along the same constrained paths (main env)."""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from fsm import RegexFSM, build_index, token_strings  # noqa: E402

R = HERE / "results"
spec = json.loads((R / "constrained_token_paths.json").read_text())
ref = json.loads((R / "outlines_allowed.json").read_text())
tok = AutoTokenizer.from_pretrained(spec["model"])
vocab = token_strings(tok)
fsm = RegexFSM(spec["regex"])
index, _ = build_index(fsm, vocab)

steps = exact = 0
only_mine, only_ref = set(), set()
for path, r in zip(spec["paths"], ref["paths"]):
    state = fsm.initial
    for t, allowed_ref in zip(path, r["steps"]):
        mine = set(index[state])
        refs = set(allowed_ref) - {ref["eos"]}
        steps += 1
        exact += mine == refs
        only_mine |= mine - refs
        only_ref |= refs - mine
        state = index[state][t]
    assert r["final"] and state in fsm.finals
lines = [f"{exact}/{steps} steps have identical allowed-token sets (EOS excluded) over {len(ref['paths'])} paths.",
         f"Tokens only my index allows: {len(only_mine)} {[tok.decode([i]) for i in sorted(only_mine)][:15]}",
         f"Tokens only Outlines allows: {len(only_ref)} {[tok.convert_ids_to_tokens(i) for i in sorted(only_ref)][:15]}",
         "Every path ends in a final state under both indexes."]
(R / "outlines_check.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
