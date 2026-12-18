"""Paper 4: BM25-on-OCR vs ColPali on ViDoRe DocVQA (500 queries), scored with my own nDCG@5.

Uses this folder's own environment (colpali-engine pins its own transformers):
    cd 04-colpali && uv run python retrieval.py            # or: .venv/bin/python retrieval.py

Steps: BM25 baseline -> ColPali page + query embeddings (cached in cache/) ->
my MaxSim vs the library's scorer -> nDCG@5 with bootstrap CIs -> error analysis.
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from rank_bm25 import BM25Okapi

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from common.stats import bootstrap_ci, fmt, paired_diff  # noqa: E402

OUT, CACHE = HERE / "results", HERE / "cache"
MODEL = "vidore/colpali-v1.3"
device = "mps" if torch.backends.mps.is_available() else "cpu"
PAPER = {"BM25 on OCR (Unstructured + OCR)": 36.8, "BGE-M3 on OCR": 25.7, "ColPali": 54.4}


# ------------------------------------------------------------------ data + metric
def load():
    imgs = load_dataset("vidore/docvqa_test_subsampled", split="test")
    ocr = load_dataset("vidore/docvqa_test_subsampled_tesseract", split="test")
    pages, page_idx, ocr_text = [], {}, {}
    for r in ocr:
        ocr_text.setdefault(r["image_filename"], r["text_description"])
    queries = []
    for r in imgs:
        if r["image_filename"] not in page_idx:
            page_idx[r["image_filename"]] = len(pages)
            pages.append(r["image_filename"])
        queries.append((r["query"], page_idx[r["image_filename"]]))
    images = {}
    for r in imgs:
        images.setdefault(page_idx[r["image_filename"]], r["image"])
    return pages, [images[i] for i in range(len(pages))], [ocr_text.get(p, "") for p in pages], queries


def ndcg_at_k(ranking, relevant, k=5):
    """Binary relevance: DCG = sum over hits at rank r of 1/log2(r+1); IDCG = best possible."""
    dcg = sum(1 / math.log2(r + 2) for r, d in enumerate(ranking[:k]) if d in relevant)
    idcg = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg / idcg


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ------------------------------------------------------------------ retrievers
def bm25_scores(ocr, queries):
    bm = BM25Okapi([tokenize(t) or ["<empty>"] for t in ocr])
    return np.stack([bm.get_scores(tokenize(q)) for q, _ in queries])


def maxsim(q, d):
    """Late interaction: for every query token, the best-matching page patch; sum them.
    q: (Nq, dim), d: (Nd, dim) -> scalar."""
    return (q @ d.T).max(dim=1).values.sum()


@torch.no_grad()
def colpali_embeddings(images, queries):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "colpali_v1.3_embeddings.pt"
    if path.exists():
        return torch.load(path, weights_only=False)   # our own cache file
    from colpali_engine.models import ColPali, ColPaliProcessor
    model = ColPali.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=device).eval()
    proc = ColPaliProcessor.from_pretrained(MODEL)
    t0, D = time.time(), []
    for i in range(0, len(images), 4):
        batch = proc.process_images([im.convert("RGB") for im in images[i:i + 4]]).to(device)
        D += [e.float().cpu() for e in model(**batch)]
        if i % 40 == 0:
            print(f"  pages {i + 4}/{len(images)}  {time.time() - t0:.0f}s", flush=True)
    page_s = (time.time() - t0) / len(images)
    Q = []
    for i in range(0, len(queries), 16):
        batch = proc.process_queries([q for q, _ in queries[i:i + 16]]).to(device)
        Q += [e.float().cpu() for e in model(**batch)]
    # padded query tokens come back as zero vectors and add nothing to MaxSim; drop them
    Q = [q[q.abs().sum(-1) > 0] for q in Q]
    # library scorer on a slice, to check my MaxSim against it
    lib = proc.score_multi_vector(Q[:50], D).numpy()
    emb = dict(D=D, Q=Q, lib_scores_first50=lib, sec_per_page=page_s)
    torch.save(emb, path)
    return emb


def main():
    OUT.mkdir(exist_ok=True)
    pages, images, ocr, queries = load()
    rel = [{p} for _, p in queries]
    print(f"{len(queries)} queries over {len(pages)} unique pages")

    bm = bm25_scores(ocr, queries)
    rank_bm = [list(np.argsort(-s)) for s in bm]
    nd_bm = np.array([ndcg_at_k(r, g) for r, g in zip(rank_bm, rel)])
    print("BM25 nDCG@5:", fmt(*bootstrap_ci(nd_bm, n_boot=5000)))

    emb = colpali_embeddings(images, queries)
    D = emb["D"]
    Dpad = torch.nn.utils.rnn.pad_sequence(D, batch_first=True)          # zero rows add 0 to a max
    mine = np.stack([torch.einsum("qd,pnd->pqn", q, Dpad).max(-1).values.sum(-1).numpy() for q in emb["Q"]])
    # spot check the einsum against the plain per-pair definition, and against colpali-engine
    assert abs(float(maxsim(emb["Q"][0], D[3])) - mine[0, 3]) < 1e-2
    lib = emb["lib_scores_first50"]
    max_abs = float(np.abs(lib - mine[:50]).max())
    same_rank = float(np.mean(lib.argmax(1) == mine[:50].argmax(1)))
    rank_cp = [list(np.argsort(-s)) for s in mine]
    nd_cp = np.array([ndcg_at_k(r, g) for r, g in zip(rank_cp, rel)])
    d, se, lo, hi, corr = paired_diff(nd_cp, nd_bm)

    res = {
        "n_queries": len(queries), "n_pages": len(pages),
        "bm25": bootstrap_ci(nd_bm), "colpali": bootstrap_ci(nd_cp),
        "paired_diff": [d, lo, hi], "maxsim_vs_library_max_abs_diff": max_abs,
        "maxsim_vs_library_same_top1": same_rank, "sec_per_page": emb["sec_per_page"],
        "recall_at_1": {"bm25": float(np.mean([r[0] in g for r, g in zip(rank_bm, rel)])),
                        "colpali": float(np.mean([r[0] in g for r, g in zip(rank_cp, rel)]))},
        "storage": {"colpali_vectors_per_page": float(np.mean([len(x) for x in D])),
                    "colpali_bytes_per_page_fp16": float(np.mean([len(x) for x in D])) * 128 * 2,
                    "single_vector_bytes_fp16": 128 * 2},
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))

    md = ["| Retriever | nDCG@5 (bootstrap 95% CI) | Recall@1 | Paper's DocVQA nDCG@5 |", "|---|---|---|---|",
          f"| BM25 on Tesseract OCR (mine) | {fmt(*res['bm25'])} | {100 * res['recall_at_1']['bm25']:.1f} | 36.8 (BM25 on Unstructured+OCR) |",
          f"| ColPali v1.3 + my MaxSim | {fmt(*res['colpali'])} | {100 * res['recall_at_1']['colpali']:.1f} | 54.4 (ColPali v1.0) |",
          "", f"ColPali − BM25, paired: {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]. "
          f"My MaxSim vs `colpali-engine` scorer: max |diff| {max_abs:.4f}, same top-1 page on {100 * same_rank:.0f}% of 50 queries. "
          f"Embedding speed {emb['sec_per_page']:.2f} s/page on {device}. "
          f"Index size: {res['storage']['colpali_vectors_per_page']:.0f} vectors x 128 dims per page = "
          f"{res['storage']['colpali_bytes_per_page_fp16'] / 1024:.0f} KB (fp16) vs 0.25 KB for one 128-d vector."]
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # error analysis: ColPali puts the right page first, BM25 misses it in the top 5
    wins = [i for i in range(len(queries)) if rank_cp[i][0] in rel[i] and not set(rank_bm[i][:5]) & rel[i]]
    losses = [i for i in range(len(queries)) if rank_bm[i][0] in rel[i] and not set(rank_cp[i][:5]) & rel[i]]
    pick = wins[:10]
    err = []
    figdir = OUT / "error_analysis"
    figdir.mkdir(exist_ok=True)
    for i in pick:
        q, p = queries[i]
        im = images[p].convert("RGB")
        im.thumbnail((600, 800))
        im.save(figdir / f"q{i:03d}_{pages[p]}.jpg", quality=80)
        err.append(dict(i=i, query=q, page=pages[p], bm25_rank=rank_bm[i].index(p) + 1,
                        ocr_snippet=ocr[p][:300], ocr_words=len(ocr[p].split())))
    (OUT / "error_analysis.json").write_text(json.dumps(
        dict(n_wins=len(wins), n_losses=len(losses), examples=err), indent=1, ensure_ascii=False))
    print(f"ColPali-only wins: {len(wins)}, BM25-only wins: {len(losses)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(16, 11.5))
    for ax, e in zip(axes.ravel(), err):
        ax.imshow(plt.imread(figdir / f"q{e['i']:03d}_{e['page']}.jpg"))
        ax.set_title("\n".join([e["query"][k:k + 34] for k in range(0, len(e["query"]), 34)])
                     + f"\nBM25 rank {e['bm25_rank']}", fontsize=8)
        ax.axis("off")
    fig.suptitle("10 queries where ColPali ranks the right page 1st and BM25-on-OCR misses the top 5")
    fig.tight_layout(h_pad=3)
    fig.savefig(OUT / "error_analysis.png", dpi=130)


if __name__ == "__main__":
    main()
