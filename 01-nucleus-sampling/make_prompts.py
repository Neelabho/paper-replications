"""Build a fixed set of prompts from WikiText-2 for Paper 1.

Takes the opening words of the first 100 long paragraphs in the test split,
so every decoding method continues exactly the same prompts.
"""
import json
from pathlib import Path

from datasets import load_dataset

N_PROMPTS = 100
WORDS_PER_PROMPT = 30
OUT = Path(__file__).parent / "data" / "prompts.json"


def clean(text):
    # WikiText marks hyphens, commas and decimal points inside numbers with @
    for marker, char in [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")]:
        text = text.replace(marker, char)
    return text.replace(" ,", ",").replace(" .", ".").replace(" 's", "'s")


if __name__ == "__main__":
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    prompts = []
    for line in ds["text"]:
        line = line.strip()
        if line.startswith("=") or len(line.split()) < 60:   # skip headings and short paragraphs
            continue
        prompts.append(" ".join(clean(line).split()[:WORDS_PER_PROMPT]))
        if len(prompts) == N_PROMPTS:
            break

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(prompts, indent=2, ensure_ascii=False))
    print(f"Wrote {len(prompts)} prompts to {OUT}")
