"""A small format grammar in the spirit of Sclar et al. (FormatSpread, Sec. 3).

A format only changes *spurious* features: the casing of field names, the separator
between a field name and its value, the spacing between fields, and the spacing between
examples. Meaning, demonstrations and labels never change.
"""
import itertools
import random
from dataclasses import dataclass

CASINGS = {"title": str.title, "upper": str.upper, "lower": str.lower}
SEPARATORS = [": ", " - ", ":: ", ":\n", " = ", " ", "::\n"]
FIELD_JOINS = ["\n", " ", " || ", "\n\n", "; "]
EXAMPLE_JOINS = ["\n\n", "\n\n\n", "\n"]


@dataclass(frozen=True)
class Format:
    casing: str
    sep: str
    field_join: str
    example_join: str

    def name(self):
        return f"{self.casing}|{self.sep!r}|{self.field_join!r}|{self.example_join!r}"

    def field(self, key, value):
        return f"{CASINGS[self.casing](key)}{self.sep}{value}"

    def example(self, fields, answer_key, answer=None):
        """fields: [(name, text)]; returns the example text, ending right after the
        answer separator when answer is None (that is where the model must answer)."""
        parts = [self.field(k, v) for k, v in fields]
        parts.append(self.field(answer_key, answer if answer is not None else ""))
        return self.field_join.join(parts)

    def prompt(self, instruction, demos, query_fields, answer_key):
        blocks = [self.example(f, answer_key, a) for f, a in demos]
        blocks.append(self.example(query_fields, answer_key))
        return instruction + self.example_join + self.example_join.join(blocks)


DEFAULT = Format("title", ": ", "\n", "\n\n")


def sample_formats(n=24, seed=0):
    """The default format first, then n-1 others drawn without replacement."""
    space = [Format(*c) for c in itertools.product(CASINGS, SEPARATORS, FIELD_JOINS, EXAMPLE_JOINS)]
    space.remove(DEFAULT)
    return [DEFAULT] + random.Random(seed).sample(space, n - 1)


if __name__ == "__main__":
    for f in sample_formats(4):
        print("=" * 20, f.name())
        print(f.prompt("Classify the sentiment.", [([("review", "Great film.")], "positive")],
                       [("review", "Dull and long.")], "sentiment") + "<model answers here>")
