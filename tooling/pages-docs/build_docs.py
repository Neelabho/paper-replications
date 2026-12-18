"""Build the two Pages write-ups for one paper.

    tooling/pages-docs/.venv/bin/python tooling/pages-docs/build_docs.py 1

Writes <paper folder>/writeups/<NN> Replication Report.pages and
<NN> Replication Playbook.pages (plus a PDF of each).
"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from make_pages import build, to_pages  # noqa: E402

ROOT = HERE.parent.parent
FOLDERS = {1: "01-nucleus-sampling", 2: "02-prompt-format", 3: "03-llm-judge", 4: "04-colpali",
           5: "05-guided-generation"}

if __name__ == "__main__":
    n = int(sys.argv[1])
    mod = importlib.import_module(f"papers.paper{n}")
    out = ROOT / FOLDERS[n] / "writeups"
    (out / ".build").mkdir(parents=True, exist_ok=True)
    for spec in (mod.report(ROOT / FOLDERS[n]), mod.playbook(ROOT / FOLDERS[n])):
        docx = out / ".build" / f"{spec['file']}.docx"
        build(spec, docx)
        to_pages(docx, out / f"{spec['file']}.pages", out / f"{spec['file']}.pdf")
        print("wrote", out / f"{spec['file']}.pages")
