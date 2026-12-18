"""Paper 5 core: regex -> finite state machine -> token index (Willard & Louf 2023).

Three pieces, all written here:
  * HandDateFSM: a hand-built machine for \\d{4}-\\d{2}-\\d{2} (Day 11 warm-up)
  * RegexFSM: wraps interegular's character FSM with a `walk` over a whole token string
  * build_index: for every FSM state, every vocabulary token that keeps the match alive
    and the state it leads to (the paper's sigma: Q -> P(V), Algorithm 4 in spirit)
"""
import time

import interegular
from interegular.fsm import anything_else


class HandDateFSM:
    """States 0..10 = number of characters consumed of YYYY-MM-DD. 10 is final."""
    pattern = r"\d{4}-\d{2}-\d{2}"
    initial, finals = 0, {10}

    def step(self, state, ch):
        if state >= 10:
            return None
        want_dash = state in (4, 7)
        ok = ch == "-" if want_dash else ch.isdigit() and ch.isascii()
        return state + 1 if ok else None

    def walk(self, state, s):
        for ch in s:
            state = self.step(state, ch)
            if state is None:
                return None
        return state


class RegexFSM:
    def __init__(self, pattern):
        self.pattern = pattern
        self.fsm = interegular.parse_pattern(pattern).to_fsm()
        self.initial, self.finals = self.fsm.initial, set(self.fsm.finals)
        self.map = self.fsm.map
        self.alpha = self.fsm.alphabet
        self.other = self.alpha[anything_else] if anything_else in self.alpha else None

    def step(self, state, ch):
        sym = self.alpha[ch] if ch in self.alpha else self.other
        if sym is None:
            return None
        return self.map.get(state, {}).get(sym)

    def walk(self, state, s):
        for ch in s:
            state = self.step(state, ch)
            if state is None:
                return None
        return state

    def live_states(self):
        """States from which a final state is still reachable (dead states are useless)."""
        rev = {}
        for s, tr in self.map.items():
            for t in tr.values():
                rev.setdefault(t, set()).add(s)
        live, stack = set(self.finals), list(self.finals)
        while stack:
            for p in rev.get(stack.pop(), ()):
                if p not in live:
                    live.add(p)
                    stack.append(p)
        return live


def token_strings(tok):
    """Decoded text of every token id; byte-fragment tokens (U+FFFD) become None."""
    out = []
    for i in range(len(tok)):
        s = tok.decode([i])
        out.append(None if (not s or "�" in s) else s)
    return out


def allowed_naive(fsm, state, vocab, live=None):
    """O(|V|) per step: try every token from the current state."""
    res = {}
    for tid, s in enumerate(vocab):
        if s is None:
            continue
        nxt = fsm.walk(state, s)
        if nxt is not None and (live is None or nxt in live):
            res[tid] = nxt
    return res


def build_index(fsm, vocab):
    """state -> {token id: next state}, for every live state. Done once per regex."""
    t0 = time.time()
    live = fsm.live_states()
    index = {s: allowed_naive(fsm, s, vocab, live) for s in sorted(live)}
    return index, time.time() - t0


if __name__ == "__main__":
    h = HandDateFSM()
    for s in ["2024-03-07", "2024-3-07", "20240307"]:
        st = h.walk(h.initial, s)
        print(f"hand FSM {s!r}: {'MATCH' if st in h.finals else 'no match'}")
    r = RegexFSM(r"\d{4}-\d{2}-\d{2}")
    for s in ["2024-03-07", "2024-3-07"]:
        st = r.walk(r.initial, s)
        print(f"interegular FSM {s!r}: {'MATCH' if st in r.finals else 'no match'}  states={len(r.map)}")
