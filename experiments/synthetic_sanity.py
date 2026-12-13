"""Phase 4 sanity run on synthetic data (not a paper result).

Checks that the suite runs end to end for every method and that the context
mechanism helps when exogenous events drive part of the traffic. Writes one JSON
per (method, seed) into the output folder; existing files are skipped.
"""
import os, sys, json, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ecdhfl import data as D, fl

SYN = dict(n_sensors=120, n_days=42, seed=11, inc_per_day=12, rain_per_week=2.0)
REG = dict(sensors_per_edge=8, n_fogs=3, P=12, Q=12)
TRAIN = dict(d=32, m=8, hc=32, B=16, Bf=16, tau=10, k_fog=2, k_cloud=2, R=20, eta=0.5, eta_f=0.5,
             eta_phi=0.1, mu=1.0, tau_fog=10, K_max=300, patience=5, val_max_origins=200, test_stride=3)
METHODS = ["ecdhfl", "ecd_noft", "proxyctx", "fogft", "hfl", "fedavg", "local"]
CENTRAL = {"tau": 1, "k_fog": 1, "k_cloud": 40, "R": 20}     # synchronous SGD on pooled data, same number of steps


def jobs(seeds=(0, 1, 2)):
    out = [(m, s, {}) for s in seeds for m in METHODS]
    out += [("fedavg", s, CENTRAL) for s in seeds]
    return out


def job(args, out_dir="phase4_synthetic"):
    meth, seed, over = args
    tag = "central" if over else meth
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}_seed{seed}.json")
    if os.path.exists(path):
        return path
    region = D.Region(D.make_synthetic(**SYN), **REG)
    cfg = fl.Config(method=meth, seed=seed, **{**TRAIN, **over})
    t0 = time.time()
    tr = fl.Trainer(region, cfg, log=lambda *a: None).run()
    res = tr.summary(test=True)
    res["wall_s"] = round(time.time() - t0, 1); res["tag"] = tag
    json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return path
