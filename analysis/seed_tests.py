"""Seed-level paired comparisons of the test MAE (paired t-test over the three seeds).

Reads results/all_runs.csv and prints, for Orange County and the East Bay, the per-seed
differences, the relative change and the two-sided p-value of a paired t-test.
The per-sensor Wilcoxon tests with Holm correction are in results/tests.csv
(written by campaign/summarize.py)."""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("ECDHFL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
runs = pd.read_csv(os.path.join(ROOT, "results", "all_runs.csv"))
main = runs[runs.run == runs.method]
pairs = [("ecdhfl", "hfl"), ("fogft", "hfl"), ("ecdhfl", "fogft"), ("ecd_noft", "hfl")]
for region in ["orange", "eastbay"]:
    for a, b in pairs:
        A = main[(main.region == region) & (main.method == a)].set_index("seed").mae_all
        B = main[(main.region == region) & (main.method == b)].set_index("seed").mae_all
        idx = A.index.intersection(B.index)
        rel = 100 * (A[idx] / B[idx] - 1)
        p = stats.ttest_rel(A[idx], B[idx]).pvalue
        print(f"{region:8s} {a:8s} vs {b:6s} rel% per seed {np.round(rel.values, 2)} mean {rel.mean():+.2f}% p={p:.3f}")
