"""Statistics for Section VI: seed confidence intervals, paired Wilcoxon tests with Holm correction."""
import numpy as np


def t_ci(x, level=0.95):
    """Mean and half-width of the t confidence interval over seeds."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan")
    hw = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(hw)


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test on paired samples (for example per-sensor MAE).

    Returns the p-value, the median of a - b and a bootstrap 95% CI of the mean of a - b.
    """
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    if len(diff) == 0 or np.allclose(diff, 0):
        return dict(p=1.0, median_diff=0.0, mean_diff=0.0, ci_low=0.0, ci_high=0.0, n=int(len(diff)))
    p = float(stats.wilcoxon(a[ok], b[ok], zero_method="wilcox", alternative="two-sided").pvalue)
    rng = np.random.default_rng(12345)
    boots = rng.choice(diff, (2000, len(diff))).mean(1)
    return dict(p=p, median_diff=float(np.median(diff)), mean_diff=float(diff.mean()),
                ci_low=float(np.quantile(boots, 0.025)), ci_high=float(np.quantile(boots, 0.975)), n=int(len(diff)))


def compare_to_reference(per_sensor, reference):
    """per_sensor: {method: [n_seeds, n_sensors] array}. Tests every method against `reference`
    on seed-averaged per-sensor errors and applies Holm's correction across the comparisons."""
    ref = np.nanmean(np.asarray(per_sensor[reference], float), axis=0)
    rows = []
    for meth, arr in per_sensor.items():
        if meth == reference:
            continue
        rows.append(dict(method=meth, **paired_wilcoxon(np.nanmean(np.asarray(arr, float), axis=0), ref)))
    adj = holm([r["p"] for r in rows]) if rows else []
    for r, pa in zip(rows, adj):
        r["p_holm"] = float(pa)
    return rows
