"""Write the CSV files behind Figs. 2 to 4 from the campaign summary (used by both the MATLAB and the Python figures)."""
import os as _os
ROOT = _os.environ.get("ECDHFL_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get("ECDHFL_DATA", ROOT + "/data/processed")
import os, pandas as pd, numpy as np
SUM = ROOT + "/campaign/summary" if _os.path.isdir(ROOT + "/campaign/summary") else ROOT + "/results"
LAT = ROOT + "/analysis/latency_payload.csv" if _os.path.exists(ROOT + "/analysis/latency_payload.csv") else ROOT + "/results/latency_payload.csv"
OUT = ROOT + "/figures/matlab/data"; os.makedirs(OUT, exist_ok=True)
runs = pd.read_csv(f"{SUM}/all_runs.csv"); curves = pd.read_csv(f"{SUM}/curves.csv")
main = runs[runs.run == runs.method]                                    # untagged runs only
cur = curves.merge(runs[["region", "run", "seed", "method"]], on=["region", "run", "seed"])
cur = cur[cur.run == cur.method]
c = cur.groupby(["region", "method", "round"], as_index=False).val_mae.mean()
c.to_csv(f"{OUT}/fig2_curves.csv", index=False)
metrics = ["mae_all", "mae_15min", "mae_30min", "mae_60min", "mae_incident"]
mean = main.groupby(["region", "method"])[metrics].mean()
rows = []
for region in main.region.unique():
    if (region, "hfl") not in mean.index:
        continue
    base = mean.loc[(region, "hfl")]
    for meth in mean.loc[region].index:
        for k in metrics:
            rows.append(dict(region=region, method=meth, metric=k, rel_pct=100 * (mean.loc[(region, meth), k] / base[k] - 1)))
pd.DataFrame(rows).to_csv(f"{OUT}/fig3_relative.csv", index=False)
o = runs[(runs.region == "orange") & (runs.seed == 0)]
pts = [(int(r.m), r.mae_all, r.bits_total) for r in o[o.method == "ecdhfl"].itertuples()]
hfl0 = o[(o.method == "hfl") & (o.run == "hfl")].mae_all
a = pd.DataFrame(sorted(pts), columns=["m", "test_mae", "bits_per_run"]); a["hfl_mae"] = float(hfl0.iloc[0]) if len(hfl0) else np.nan
a.to_csv(f"{OUT}/fig4a_context_size.csv", index=False)
pd.read_csv(LAT).to_csv(f"{OUT}/fig4b_latency.csv", index=False)
print("written", os.listdir(OUT))
