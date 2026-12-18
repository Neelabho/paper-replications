"""Paper 1 metrics, written from the definitions in Holtzman et al. (Sections 4-5).

All functions work on token-id lists (GPT-2 tokens), like the paper, except
distinct_n, which the roadmap defines on words.
"""
import math
import random
from collections import Counter

import numpy as np


def ngrams(seq, n):
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def distinct_n(texts, n=2):
    """Unique word n-grams / total word n-grams across all texts. 1.0 = nothing repeats."""
    grams = [g for t in texts for g in ngrams(t.split(), n)]
    return len(set(grams)) / max(len(grams), 1)


def repetition_rate(seq, n=4):
    """Fraction of n-grams in one sequence that already appeared earlier in it."""
    grams = ngrams(seq, n)
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / max(len(grams), 1)


def ends_in_loop(seq, min_len=2, min_repeats=3, max_len=50):
    """Paper's Repetition %: a phrase of >= 2 tokens repeats >= 3 times
    back-to-back at the very end of the generation."""
    for L in range(min_len, max_len + 1):
        if len(seq) < L * min_repeats:
            break
        tail = seq[-L:]
        if all(seq[-(k + 1) * L: len(seq) - k * L] == tail for k in range(min_repeats)):
            return True
    return False


def zipf_coefficient(seqs, top=5000):
    """Slope of log-frequency vs log-rank over the most frequent tokens (sign flipped)."""
    counts = np.array(sorted(Counter(t for s in seqs for t in s).values(), reverse=True)[:top])
    ranks = np.arange(1, len(counts) + 1)
    slope = np.polyfit(np.log(ranks), np.log(counts), 1)[0]
    return -slope


def bleu4(hyp, refs):
    """Corpus-style BLEU-4 of one hypothesis against several references (uniform weights,
    brevity penalty against the closest reference length, +1 smoothing)."""
    if len(hyp) < 4:
        return 0.0
    logs = 0.0
    for n in range(1, 5):
        h = Counter(ngrams(hyp, n))
        max_ref = Counter()
        for r in refs:
            for g, c in Counter(ngrams(r, n)).items():
                max_ref[g] = max(max_ref[g], c)
        clipped = sum(min(c, max_ref[g]) for g, c in h.items())
        logs += math.log((clipped + 1) / (sum(h.values()) + 1)) / 4
    closest = min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]
    bp = 1.0 if len(hyp) > closest else math.exp(1 - closest / len(hyp))
    return bp * math.exp(logs)


def self_bleu4(seqs, sample=100, seed=0):
    """Mean BLEU-4 of each generation against all the others (paper: 1000 vs 4999)."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(seqs)), min(sample, len(seqs)))
    return float(np.mean([bleu4(seqs[i], seqs[:i] + seqs[i + 1:]) for i in idx]))
