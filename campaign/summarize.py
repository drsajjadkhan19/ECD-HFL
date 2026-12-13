"""Summarize the Phase 5 campaign: tables of test metrics, paired tests, curves, all as CSV."""
import os as _os
ROOT = _os.environ.get("ECDHFL_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get("ECDHFL_DATA", ROOT + "/data/processed")
import json, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ROOT)
from ecdhfl.stats import t_ci, holm, paired_wilcoxon

RUNS = ROOT + "/campaign/runs"; OUT = ROOT + "/campaign/summary"; os.makedirs(OUT, exist_ok=True)
METRICS = ["mae_all", "rmse_all", "mape_all", "mae_15min", "mae_30min", "mae_60min", "rmse_60min", "mae_incident"]
rows, curves, per_sensor = [], [], {}
for f in sorted(glob.glob(f"{RUNS}/*/*.json")):
    region = os.path.basename(os.path.dirname(f)); name = os.path.basename(f)[:-5]
    r = json.load(open(f)); c = r["config"]; tag = name.rsplit("_seed", 1)[0]
    rec = dict(region=region, run=tag, method=c["method"], seed=c["seed"], eta=c["eta"], m=c["m"], K_max=c["K_max"],
               R=c["R"], N=r["N"], E=r["E"], F=r["F"], D=r["D"], bits_total=r["bits_total"], wall_s=r.get("wall_s"),
               fog_steps=int(np.sum(r["fog_steps"])), n_incident=r["test"]["n_incident"],
               best_val=min(h["val_mae"] for h in r["history"]), last_val=r["history"][-1]["val_mae"])
    rec.update({k: r["test"][k] for k in METRICS})
    for k, v in r["bits"].items():
        rec["bits_" + k] = v
    rows.append(rec)
    for h in r["history"]:
        curves.append(dict(region=region, run=tag, seed=c["seed"], round=h["round"], val_mae=h["val_mae"], bits=h["bits_total"]))
    per_sensor[(region, tag, c["seed"])] = (np.array(r["test"]["sensor_mae"]), np.array(r["test"]["sensor_mae_incident"], float))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/all_runs.csv", index=False)
pd.DataFrame(curves).to_csv(f"{OUT}/curves.csv", index=False)

# seed means and 95% t intervals
agg = []
for (region, run), g in df.groupby(["region", "run"]):
    a = dict(region=region, run=run, method=g.method.iloc[0], seeds=len(g))
    for k in METRICS + ["bits_total"]:
        mu, hw = t_ci(g[k].values); a[k] = mu; a[k + "_ci"] = hw
    agg.append(a)
agg = pd.DataFrame(agg); agg.to_csv(f"{OUT}/table_main.csv", index=False)

# paired Wilcoxon over sensors (seed-averaged per-sensor MAE), ECD-HFL against each other run, Holm-corrected per region
tests = []
for region in df.region.unique():
    runs = sorted({t for (rg, t, s) in per_sensor if rg == region})
    def mean_sensor(tag, which):
        xs = [v[which] for (rg, t, s), v in per_sensor.items() if rg == region and t == tag]
        return np.nanmean(np.stack(xs), 0) if xs else None
    if "ecdhfl" not in runs:
        continue
    ref, ref_i = mean_sensor("ecdhfl", 0), mean_sensor("ecdhfl", 1)
    block = []
    for t in runs:
        if t == "ecdhfl" or t.startswith("ecdhfl_"):
            continue
        b, b_i = mean_sensor(t, 0), mean_sensor(t, 1)
        ok = np.isfinite(ref_i) & np.isfinite(b_i)
        p_all = paired_wilcoxon(ref, b)["p"]; p_inc = paired_wilcoxon(ref_i[ok], b_i[ok])["p"]
        block.append(dict(region=region, other=t, sensors=len(ref), ecd_better_share=float(np.mean(ref < b)),
                          median_diff=float(np.median(ref - b)), p_all=p_all,
                          sensors_inc=int(ok.sum()), median_diff_inc=float(np.median(ref_i[ok] - b_i[ok])), p_inc=p_inc))
    if block:
        adj = holm([x["p_all"] for x in block]); adj_i = holm([x["p_inc"] for x in block])
        for x, a1, a2 in zip(block, adj, adj_i):
            x["p_all_holm"] = a1; x["p_inc_holm"] = a2
        tests += block
pd.DataFrame(tests).to_csv(f"{OUT}/tests.csv", index=False)
show = ["region", "run", "seeds", "mae_all", "mae_all_ci", "rmse_all", "mae_15min", "mae_60min", "mae_incident", "bits_total"]
print(agg[show].round(4).to_string(index=False))
if tests:
    print(pd.DataFrame(tests)[["region", "other", "ecd_better_share", "median_diff", "p_all_holm", "median_diff_inc", "p_inc_holm"]].round(4).to_string(index=False))
