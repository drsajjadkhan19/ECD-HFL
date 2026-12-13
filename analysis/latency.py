"""Proposition 1 payload and round latency for the Orange hierarchy (N=990, E=33, F=3, D=4844).
Link settings are this study's picks: a 6G-like setting following IMT-2030 targets and a 5G-like reference."""
import os as _os
ROOT = _os.environ.get("ECDHFL_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get("ECDHFL_DATA", ROOT + "/data/processed")
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, ROOT)
from ecdhfl import comm as C
N, E, F, D = 990, 33, 3, 4844
tau, kf, kc, B, b, tau_fog = 10, 2, 2, 16, 32, 10
Ne = N / E
settings = {
  "6G": dict(W_ul=400e6, W_dl=400e6, P_ul=0.2, P_dl=1.0, d=300.0, R_bh=10e9, R_core=100e9),
  "5G": dict(W_ul=100e6, W_dl=100e6, P_ul=0.2, P_dl=1.0, d=300.0, R_bh=1e9, R_core=10e9),
}
delta_s, delta_psi, delta_f = 1e-3, 1e-4, 5e-3
rows = []
for name, s in settings.items():
    R_ul = float(C.uplink_rate(s["W_ul"], int(round(Ne)), s["P_ul"], s["d"]))
    R_dl = float(C.multicast_rate(s["W_dl"], s["P_dl"], s["d"]))
    for m in [0, 2, 4, 8, 16, 32]:
        for meth in (["hfl"] if m == 0 else ["ecd_noft", "ecdhfl"]):
            ctx = meth != "hfl"
            lat = C.round_latency(D, tau, kf, kc, B, max(m, 1), tau_fog, R_ul, R_dl, s["R_bh"], s["R_core"],
                                  delta_s, delta_f if meth == "ecdhfl" else 0.0, b=b, context=ctx, ctx_grad=ctx, delta_psi=delta_psi)
            bits = C.total(C.payload_bits(meth, D, N, E, F, tau, kf, kc, B, max(m, 1), b))
            rows.append(dict(setting=name, method=meth, m=m, R_ul_Mbps=R_ul / 1e6, R_dl_Mbps=R_dl / 1e6,
                             latency_s=lat, payload_Mbit=bits / 1e6))
    # HFL with fog fine-tuning only (no context), for reference
df = pd.DataFrame(rows); df.to_csv(ROOT + "/analysis/latency_payload.csv", index=False)
print(df.round(4).to_string(index=False))
h = df[(df.method == "hfl")].set_index("setting"); e = df[(df.method == "ecdhfl") & (df.m == 8)].set_index("setting")
for st in settings:
    print(st, "payload +%.1f%%" % (100 * (e.payload_Mbit[st] / h.payload_Mbit[st] - 1)), "latency +%.1f%%" % (100 * (e.latency_s[st] / h.latency_s[st] - 1)),
          "bound 2*tau*B*m/D = %.3f" % (2 * tau * B * 8 / D), "uplink factor %.3f" % (1 + tau * B * 8 / D))
