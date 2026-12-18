"""Shared text for the two write-ups every replication gets.

Document 1, "Replication Report", follows the structure that the ML Reproducibility
Challenge (MLRC) and ReScience C ask replicators to use: a one-page reproducibility
summary, the claims under test, methodology, results next to the paper's numbers,
and an honest discussion of what did and did not reproduce.

Document 2, "Replication Playbook", is the practitioner's lab notebook: the process
a replicator actually follows, the decisions made, the checks that caught bugs,
and how someone else can rerun everything.
"""

ACCENTS = {1: "C0392B", 2: "D35400", 3: "16A085", 4: "2E86C1", 5: "8E44AD"}

HOW_REPLICATORS_WORK = [
    "**Read in three passes (Keshav).** Pass 1 (15 min): title, abstract, figures, conclusion; write the "
    "claim in one sentence. Pass 2 (45 min): the method; find the single table or number to reproduce. "
    "Pass 3 (while building): reread the exact algorithm as you code it.",
    "**Turn the paper into testable claims.** MLRC reports open with a 'scope of reproducibility' that lists "
    "each claim and the evidence that would support or refute it, so success is defined before any code runs.",
    "**Pin and isolate the environment.** One lock file per environment; a separate environment for any "
    "library that pins its own dependencies; every cache inside the project folder.",
    "**Write the core mechanism yourself; borrow the plumbing.** The part the paper is about is written from "
    "the equations. Loading data and models uses standard libraries.",
    "**Check the core against a trusted reference.** Before trusting a number, compare the from-scratch "
    "implementation with a library on a small case (same seed, same inputs).",
    "**Run tiny first, then full.** A --quick mode (a handful of examples) runs in seconds and catches "
    "shape and parsing bugs before an hour-long run does.",
    "**Make long runs resumable.** Cache finished pieces to disk so a crash, sleep or reboot loses minutes, "
    "not hours.",
    "**Report numbers next to the paper's, with uncertainty.** Every metric gets a confidence interval or a "
    "noise baseline, and every gap from the paper gets an explanation (model size, data, sample count).",
    "**Write down deviations as you make them.** Smaller model, fewer samples, different dataset: each one is "
    "a line in the report, not a surprise for the reader.",
    "**Publish what it takes to rerun.** Exact commands, versions, seeds, hardware and run time.",
]

MLRC_SUMMARY_HEADINGS = ["Scope of reproducibility", "Methodology", "Results", "What was easy",
                         "What was difficult", "Communication with original authors"]


def md_table(path):
    """Parse a simple GitHub markdown table file into rows (first table only)."""
    rows = []
    for line in open(path):
        line = line.strip()
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip().replace("**", "").replace("*", "") for c in line.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):
            continue
        rows.append(cells)
    return rows


def md_tables(path):
    """All tables in a markdown file, as a list of row lists."""
    tables, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith("|"):
            cells = [c.strip().replace("**", "").replace("*", "") for c in line.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables
