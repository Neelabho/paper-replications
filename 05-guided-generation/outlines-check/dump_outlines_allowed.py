"""Run in this folder's own env:  .venv/bin/python dump_outlines_allowed.py
Follows my constrained token paths through the reference Outlines index and records the
allowed-token set at every step, so compare_outlines.py can diff it against my index."""
import json
from pathlib import Path

from outlines_core import Index, Vocabulary

R = Path(__file__).parent.parent / "results"
spec = json.loads((R / "constrained_token_paths.json").read_text())
vocab = Vocabulary.from_pretrained(spec["model"])
index = Index(spec["regex"], vocab)
out = []
for path in spec["paths"][:10]:
    state, steps = index.get_initial_state(), []
    for t in path:
        steps.append(sorted(index.get_allowed_tokens(state)))
        state = index.get_next_state(state, t)
        if state is None:
            steps.append("REJECTED")
            break
    out.append(dict(steps=steps, final=state is not None and index.is_final_state(state)))
(R / "outlines_allowed.json").write_text(json.dumps(dict(eos=vocab.get_eos_token_id(), paths=out)))
print("dumped", len(out), "paths")
