"""Paper 2 analysis: spread table, noise check, cross-model format agreement, plot.

    python 02-prompt-format/analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from common.stats import ci95, fmt, paired_diff  # noqa: E402

R = HERE / "results"
data = json.loads((R / "correct.json").read_text())
formats = data["formats"]
runs = {k: np.array(v) for k, v in data["runs"].items()}
models = sorted({k.split("|")[0] for k in runs})
tasks = list(dict.fromkeys(k.split("|")[1] for k in runs))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def noise_spread(p, n, k, sims=20_000, seed=0):
    """Spread (max - min) we would see from k formats that are all truly p accurate,
    each measured on n examples: pure sampling noise. Returns the 95th percentile."""
    rng = np.random.default_rng(seed)
    accs = rng.binomial(n, p, (sims, k)) / n
    return float(np.percentile(accs.max(1) - accs.min(1), 95))


rows, summary = [], {}
for t in tasks:
    for m in models:
        c = runs[f"{m}|{t}"]
        acc = c.mean(1)
        best, worst = acc.argmax(), acc.argmin()
        d, se, lo, hi, _ = paired_diff(c[best], c[worst])
        noise95 = noise_spread(acc.mean(), c.shape[1], c.shape[0])
        summary[f"{m}|{t}"] = dict(min=acc.min(), median=float(np.median(acc)), max=acc.max(),
                                   spread=acc.max() - acc.min(), default=acc[0], noise95=noise95,
                                   best=formats[best], worst=formats[worst],
                                   best_minus_worst_ci=(lo, hi))
        rows.append(f"| {t} | {m.split('/')[1]} | {100 * acc.min():.1f} | {100 * np.median(acc):.1f} | "
                    f"{100 * acc.max():.1f} | **{100 * (acc.max() - acc.min()):.1f}** | {100 * noise95:.1f} | "
                    f"{100 * d:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] | {100 * acc[0]:.1f} |")

table = ["| Task | Model | Min | Median | Max | Spread | Noise-only spread (95th pct) | "
         "Best − worst, paired 95% CI | Default format |", "|---|---|---|---|---|---|---|---|---|"] + rows

corr_rows = ["| Task | Spearman ρ of format accuracies (0.6B vs 1.7B) | Same best format? | "
             "0.6B's best format, rank for 1.7B |", "|---|---|---|---|"]
for t in tasks:
    a, b = runs[f"{models[0]}|{t}"].mean(1), runs[f"{models[1]}|{t}"].mean(1)
    rank_b = int((b > b[a.argmax()]).sum()) + 1
    corr_rows.append(f"| {t} | {spearman(a, b):+.2f} | {'yes' if a.argmax() == b.argmax() else 'no'} | "
                     f"{rank_b} of {len(a)} |")
    summary[f"corr|{t}"] = spearman(a, b)

ci_rows = ["| Task | Model | Default format accuracy, 95% CI | Best format | Worst format |", "|---|---|---|---|---|"]
for t in tasks:
    for m in models:
        c = runs[f"{m}|{t}"]
        s = summary[f"{m}|{t}"]
        ci_rows.append(f"| {t} | {m.split('/')[1]} | {fmt(*ci95(c[0]))} | `{s['best']}` | `{s['worst']}` |")

md = "\n".join(["## Spread across 24 formats (accuracy %, 200 examples each)", *table, "",
                "## Do models agree on which format is best?", *corr_rows, "",
                "## Format details", *ci_rows]) + "\n"
(R / "table.md").write_text(md)
(R / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(md)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, len(tasks), figsize=(12, 4), sharey=False)
colors = {models[0]: "#e07b39", models[1]: "#3a7dc9"}
for ax, t in zip(axes, tasks):
    for j, m in enumerate(models):
        acc = 100 * runs[f"{m}|{t}"].mean(1)
        x = j + np.random.default_rng(j).uniform(-0.12, 0.12, len(acc))
        ax.scatter(x, acc, s=22, alpha=0.75, color=colors[m], label=m.split("/")[1])
        ax.scatter([j], [acc[0]], s=110, marker="*", color="black", zorder=3)
        ax.hlines(np.median(acc), j - 0.25, j + 0.25, color="black", lw=1)
    ax.set_xticks([0, 1], [m.split("/")[1] for m in models])
    ax.set_title(t)
    ax.set_ylabel("accuracy (%)")
    ax.set_xlim(-0.6, 1.6)
fig.suptitle("Same task, same examples, 24 equivalent prompt formats (★ = default format)")
fig.tight_layout()
fig.savefig(R / "accuracy_by_format.png", dpi=150)
print("saved plot")
