"""Paper 1 metrics. Fill these in on Day 2."""


def distinct_n(texts, n=2):
    """Unique n-grams divided by total n-grams across all texts (word level).
    1.0 means no n-gram ever repeats."""
    raise NotImplementedError


def repetition_rate(text, n=4):
    """Fraction of n-grams in one text that already appeared earlier in it."""
    raise NotImplementedError
