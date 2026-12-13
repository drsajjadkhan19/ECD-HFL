# Python renderings of Figs. 2 to 4 (same data and design as ecdhfl_figures.m). Exec'd after the figure-style helpers load.
import os as _os
ROOT = _os.environ.get("ECDHFL_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import pandas as pd, numpy as np, matplotlib.pyplot as plt
D = ROOT + "/figures/matlab/data"; OUT = ROOT + "/figures/out"
NAMES = ["fedavg", "hfl", "fogft", "proxyctx", "ecd_noft", "ecdhfl"]
LAB = dict(fedavg="FedAvg", hfl="HFL", fogft="FogFT", proxyctx="ProxyCtx", ecd_noft="ECD-noFT", ecdhfl="ECD-HFL", local="Local")
COL = dict(fedavg="#999999", hfl="#4D4D4D", fogft="#CC79A7", proxyctx="#E69F00", ecd_noft="#56B4E9", ecdhfl="#D55E00")
REG = [("orange", "Orange"), ("eastbay", "East Bay")]
checks = {}

def fig2():
    c = pd.read_csv(f"{D}/fig2_curves.csv")
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=False)
    # Methods: fig2_convergence.pdf
    # 1. Validation MAE (mph) on 400 validation origins after each cloud round, for every method.
    # 2. Lines are means over the seeds run for each method (three for HFL, FogFT, ECD-noFT, ECD-HFL; one otherwise).
    for ax, (r, rl) in zip(axs, REG):
        for m in NAMES:
            d = c[(c.region == r) & (c.method == m)]
            if len(d):
                ax.plot(d["round"], d.val_mae, color=COL[m], lw=1.6 if m == "ecdhfl" else 1.0, label=LAB[m])
        ax.set_title(rl, fontsize=8); ax.set_xlabel("Cloud round"); ax.margins(x=0.02, y=0.05)
    axs[0].set_ylabel("Validation MAE (mph)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(f"{OUT}/fig2_convergence.pdf"); checks["fig2"] = render_check(fig, final_width_in=3.5, min_pt=6.5)
    fig.savefig("figures/out/fig2_preview.png", dpi=200); plt.close(fig)

def fig3():
    t = pd.read_csv(f"{D}/fig3_relative.csv")
    metrics = [("mae_15min", "15"), ("mae_30min", "30"), ("mae_60min", "60"), ("mae_incident", "Inc.")]
    show = ["fogft", "proxyctx", "ecd_noft", "ecdhfl"]
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
    # Methods: fig3_relative_mae.pdf
    # 1. Test MAE of each method divided by the test MAE of HFL in the same region, minus one, in percent.
    # 2. MAE per method is the mean over its seeds; horizons 15, 30 and 60 min, and origins with an incident within 2 km in the next hour.
    w = 0.2
    for ax, (r, rl) in zip(axs, REG):
        for k, m in enumerate(show):
            y = [t[(t.region == r) & (t.method == m) & (t.metric == mk)].rel_pct.values for mk, _ in metrics]
            y = [v[0] if len(v) else np.nan for v in y]
            ax.bar(np.arange(4) + (k - 1.5) * w, y, width=w, color=COL[m], label=LAB[m])
        ax.axhline(0, color="0.3", lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in metrics], fontsize=7)
        ax.set_title(rl, fontsize=8); ax.set_xlabel("Horizon (min) or incident")
    axs[0].set_ylabel("MAE change vs HFL (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/fig3_relative_mae.pdf"); checks["fig3"] = render_check(fig, final_width_in=3.5, min_pt=6.5)
    fig.savefig("figures/out/fig3_preview.png", dpi=200); plt.close(fig)

def fig4():
    a = pd.read_csv(f"{D}/fig4a_context_size.csv"); L = pd.read_csv(f"{D}/fig4b_latency.csv")
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.05))
    # Methods: fig4_context_cost.pdf
    # 1. (a) Test MAE of ECD-HFL on Orange, seed 0, for context sizes m = 2, 4, 8, 16; dashed line: HFL, seed 0.
    # 2. (b) Cloud-round latency from Proposition 1 for the Orange hierarchy (990 sensors, 33 edges, 3 fogs, D = 4,844).
    # 3. Link settings: 6G 400 MHz, 10 and 100 Gb/s wired; 5G 100 MHz, 1 and 10 Gb/s; compute times 1, 0.1 and 5 ms.
    ax = axs[0]
    ax.plot(a.m, a.test_mae, "-o", color=COL["ecdhfl"], ms=3, label="ECD-HFL")
    ax.axhline(a.hfl_mae.iloc[0], color=COL["hfl"], ls="--", lw=0.9, label="HFL")
    ax.set_xscale("log", base=2); ax.set_xticks(a.m); ax.set_xticklabels(a.m.astype(int))
    ax.set_xlabel("Context size m"); ax.set_ylabel("Test MAE (mph)"); ax.set_title("(a) Accuracy", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="center right"); ax.margins(y=0.25)
    ax = axs[1]
    for st, ls in [("6G", "-"), ("5G", "--")]:
        for m, nm in [("ecd_noft", "ECD-noFT"), ("ecdhfl", "ECD-HFL")]:
            d = L[(L.setting == st) & (L.method == m)].sort_values("m")
            ax.plot(d.m, 1e3 * d.latency_s, ls, color=COL[m], lw=1.1, label=nm if st == "6G" else None)
        ax.axhline(1e3 * L[(L.setting == st) & (L.method == "hfl")].latency_s.iloc[0], color=COL["hfl"], ls=ls, lw=0.8, label="HFL" if st == "6G" else None)
    ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels([2, 4, 8, 16, 32])
    ax.set_xlabel("Context size m"); ax.set_ylabel("Round latency (ms)"); ax.set_title("(b) 6G solid, 5G dashed", fontsize=8)
    ax.set_ylim(0, 320); ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.6)
    for a_ in axs: a_.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_context_cost.pdf"); checks["fig4"] = render_check(fig, final_width_in=3.5, min_pt=6.5)
    fig.savefig("figures/out/fig4_preview.png", dpi=200); plt.close(fig)
