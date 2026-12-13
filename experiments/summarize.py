"""Summarise a folder of run JSON files: mean and 95% t-CI over seeds, paired Wilcoxon vs a reference with Holm."""
import os, sys, json, glob, csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ecdhfl import stats as S

KEYS = ["mae_all", "rmse_all", "mape_all", "mae_15min", "mae_30min", "mae_60min", "mae_incident"]


def load(folder):
    runs = {}
    for p in sorted(glob.glob(os.path.join(folder, "*_seed*.json"))):
        r = json.load(open(p))
        tag = r.get("tag") or os.path.basename(p).rsplit("_seed", 1)[0]
        runs.setdefault(tag, []).append(r)
    return runs


def summarize(folder, reference="ecdhfl", out_csv=None):
    runs = load(folder)
    rows = []
    for tag, rs in runs.items():
        row = {"method": tag, "seeds": len(rs)}
        for k in KEYS:
            m, hw = S.t_ci([r["test"][k] for r in rs]); row[k] = m; row[k + "_ci"] = hw
        row["bits_per_round"] = np.mean([r["bits_total"] / r["config"]["R"] for r in rs])
        row["wall_s"] = np.mean([r["wall_s"] for r in rs])
        rows.append(row)
    per_sensor = {t: [r["test"]["sensor_mae"] for r in rs] for t, rs in runs.items()}
    per_sensor_inc = {t: [r["test"]["sensor_mae_incident"] for r in rs] for t, rs in runs.items()}
    tests = S.compare_to_reference(per_sensor, reference) if reference in runs else []
    tests_inc = S.compare_to_reference(per_sensor_inc, reference) if reference in runs else []
    if out_csv:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        with open(out_csv.replace(".csv", "_wilcoxon.csv"), "w", newline="") as fh:
            allt = [dict(subset="all", **t) for t in tests] + [dict(subset="incident", **t) for t in tests_inc]
            w = csv.DictWriter(fh, fieldnames=list(allt[0].keys())); w.writeheader(); w.writerows(allt)
    return rows, tests, tests_inc


if __name__ == "__main__":
    rows, tests, tinc = summarize(sys.argv[1], out_csv=sys.argv[2] if len(sys.argv) > 2 else None)
    for r in sorted(rows, key=lambda r: r["mae_all"]):
        print(f"{r['method']:8s} n={r['seeds']} MAE {r['mae_all']:.3f}±{r['mae_all_ci']:.3f}  60min {r['mae_60min']:.3f}  incident {r['mae_incident']:.3f}±{r['mae_incident_ci']:.3f}  Mbit/round {r['bits_per_round']/1e6:.1f}  {r['wall_s']:.0f}s")
    for t in tests:
        print("vs ecdhfl (all sensors)", t["method"], f"mean diff {t['mean_diff']:+.4f} [{t['ci_low']:+.4f},{t['ci_high']:+.4f}] p_holm {t['p_holm']:.2e}")
    for t in tinc:
        print("vs ecdhfl (incident)", t["method"], f"mean diff {t['mean_diff']:+.4f} [{t['ci_low']:+.4f},{t['ci_high']:+.4f}] p_holm {t['p_holm']:.2e}")
