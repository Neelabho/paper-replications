"""Error bars for evals, following Miller, "Adding Error Bars to Evals" (2024).

Every function takes plain per-question scores (0/1 or real numbers) as lists or arrays.
"""
import numpy as np

Z95 = 1.959963984540054


def mean_se(x):
    """Mean and standard error of the mean (Miller Eq. 1-2)."""
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def ci95(x):
    """Mean with a normal-approximation 95% confidence interval: (mean, lo, hi)."""
    m, se = mean_se(x)
    return m, m - Z95 * se, m + Z95 * se


def wilson_ci(x):
    """95% Wilson score interval for a proportion of 0/1 outcomes: stays inside [0, 1]
    and behaves at 0% or 100%, where the normal approximation breaks down."""
    x = np.asarray(x, float)
    n, p = len(x), x.mean()
    denom = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / denom
    half = Z95 * np.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / denom
    return p, centre - half, centre + half


def paired_diff(a, b):
    """System A minus system B on the same questions (Miller Sec. 4).
    Returns (mean diff, se, lo, hi, correlation of a and b). Pairing removes the
    question-difficulty variance both systems share, so the SE shrinks when corr > 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    m, se = mean_se(d)
    corr = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
    return m, se, m - Z95 * se, m + Z95 * se, corr


def clustered_se(x, clusters):
    """SE of the mean when scores come in correlated groups, e.g. several judgements of
    the same question (Miller Sec. 3, Eq. 4): sum residuals within each cluster first."""
    x = np.asarray(x, float)
    clusters = np.asarray(clusters)
    resid = x - x.mean()
    sums = np.array([resid[clusters == c].sum() for c in np.unique(clusters)])
    n = len(x)
    return np.sqrt((sums ** 2).sum()) / n


def clustered_ci95(x, clusters):
    m = float(np.mean(x))
    se = clustered_se(x, clusters)
    return m, m - Z95 * se, m + Z95 * se


def bootstrap_ci(x, stat=np.mean, n_boot=10_000, seed=0, clusters=None):
    """Percentile bootstrap 95% CI. With clusters, resample whole clusters."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if clusters is None:
        idx = rng.integers(0, len(x), (n_boot, len(x)))
        boots = np.array([stat(x[i]) for i in idx])
    else:
        clusters = np.asarray(clusters)
        groups = [x[clusters == c] for c in np.unique(clusters)]
        boots = np.array([stat(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
                          for _ in range(n_boot)])
    return float(stat(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt(m, lo, hi, pct=True, digits=1):
    """'71.3 [68.1, 74.5]' style string."""
    k = 100 if pct else 1
    return f"{m * k:.{digits}f} [{lo * k:.{digits}f}, {hi * k:.{digits}f}]"


if __name__ == "__main__":  # quick self-test
    rng = np.random.default_rng(0)
    a = rng.random(500) < 0.7
    b = a ^ (rng.random(500) < 0.1)
    print("A:", fmt(*ci95(a)), " B:", fmt(*ci95(b)), " Wilson 10/10:", fmt(*wilson_ci(np.ones(10))))
    m, se, lo, hi, c = paired_diff(a, b)
    print(f"paired A-B: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], corr {c:.2f}")
    q = np.repeat(np.arange(100), 5)
    print("clustered SE:", round(clustered_se(a, q), 4), "vs naive", round(mean_se(a)[1], 4))
    print("bootstrap:", fmt(*bootstrap_ci(a, n_boot=2000)))
