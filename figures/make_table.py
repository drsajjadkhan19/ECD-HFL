"""LaTeX Table III from the campaign summary (seed means with 95% t half-widths)."""
import os as _os
ROOT = _os.environ.get("ECDHFL_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import pandas as pd, numpy as np
S = ROOT + "/campaign/summary" if _os.path.isdir(ROOT + "/campaign/summary") else ROOT + "/results"
t = pd.read_csv(f"{S}/table_main.csv"); t = t[t.run == t.method]
order = [("local", "Local"), ("fedavg", "FedAvg \\cite{mcmahan2017fedavg}"), ("hfl", "HFL \\cite{liu2020hierfavg}"),
         ("fogft", "FogFT"), ("proxyctx", "ProxyCtx"), ("ecd_noft", "ECD-noFT"), ("ecdhfl", "ECD-HFL")]
cols = [("mae_all", 3), ("rmse_all", 3), ("mape_all", 2), ("mae_60min", 3), ("mae_incident", 3)]
regions = ["orange", "eastbay"]
best = {(r, c): t[t.region == r][c].min() for r in regions for c, _ in cols}
lines = []
for m, lab in order:
    cells = [lab]
    for r in regions:
        row = t[(t.region == r) & (t.method == m)]
        for c, d in cols:
            if row.empty:
                cells.append("--"); continue
            v = row[c].iloc[0]; hw = row[c + "_ci"].iloc[0]
            s = f"{v:.{d}f}"
            if np.isfinite(hw) and c == "mae_all":
                s += f"$\\pm${hw:.{d}f}"
            if np.isclose(v, best[(r, c)]):
                s = "\\textbf{" + s + "}"
            cells.append(s)
    lines.append(" & ".join(cells) + "\\\\")
tex = r"""\begin{table*}[!t]\centering
\caption{Test Errors in mph (MAPE in \%), Mean Over Seeds With 95\% Half-Width for MAE}\label{tab:main}
\footnotesize\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccccccccc@{}}\toprule
 & \multicolumn{5}{c}{Orange (990 sensors)} & \multicolumn{5}{c}{East Bay (1,016 sensors)}\\\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Method & MAE & RMSE & MAPE & MAE 60 & Incident & MAE & RMSE & MAPE & MAE 60 & Incident\\\midrule
""" + "\n".join(lines) + r"""
\bottomrule\end{tabular}\end{table*}
"""
(_os.makedirs(ROOT + "/figures/out", exist_ok=True), open(ROOT + "/figures/out/tab_main.tex", "w"))[1].write(tex)
print(tex)
