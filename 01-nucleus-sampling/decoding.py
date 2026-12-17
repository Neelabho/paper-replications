"""Paper 1: your own decoding loop. Fill in each TODO yourself (Days 1 and 2).

Every pick_* function gets the raw logits for the next position
(a 1-D tensor with one score per vocabulary token) and returns one token id.

Run from the project folder:   python 01-nucleus-sampling/decoding.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "openai-community/gpt2-large"
device = "mps" if torch.backends.mps.is_available() else "cpu"


def pick_greedy(logits):
    """Day 1: the id of the highest-scoring token."""
    raise NotImplementedError


def pick_sample(logits, temperature=1.0):
    """Day 1: divide logits by temperature, softmax, draw one id at random."""
    raise NotImplementedError


def pick_top_k(logits, k=40, temperature=1.0):
    """Day 2: keep the k highest logits, renormalize, draw one id."""
    raise NotImplementedError


def pick_top_p(logits, p=0.95, temperature=1.0):
    """Day 2: sort probabilities, cumulative sum, keep the smallest set
    reaching p, renormalize, draw one id. This is nucleus sampling."""
    raise NotImplementedError


def generate(model, tok, prompt, pick, max_new_tokens=50):
    """Day 1: tokenize the prompt, then repeat: forward pass, take the
    last position's logits, call pick(logits), append the id.
    Stop at max_new_tokens or tok.eos_token_id. Return only the new text."""
    raise NotImplementedError


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()
    torch.manual_seed(0)
    print(generate(model, tok, "The best way to learn machine learning is", pick_greedy))
