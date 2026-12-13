"""Command-line runner. One call trains one (method, seed) and writes one JSON file.

Examples
    python -m ecdhfl.run --data synthetic --method ecdhfl --seed 0 --out results/syn
    python -m ecdhfl.run --data 02_data/processed/orange.npz --config configs/main.json \
        --method hfl --seed 3 --out 04_results/runs/orange
Runs that already have a result file are skipped, so a batch can be resumed.
"""
import argparse, json, os, time
import numpy as np
from . import data as D, fl


def build_region(data_arg, region_kw, syn_kw):
    if data_arg == "synthetic":
        d = D.make_synthetic(**syn_kw)
    else:
        d = D.load_npz(data_arg)
    region = D.Region(d, **region_kw)
    region.d = None                      # the raw arrays are not needed after preprocessing (saves memory)
    return region


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default=None, help="JSON with keys region, synthetic, train")
    ap.add_argument("--method", default="ecdhfl", choices=fl.METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], help="override training keys, for example tau=5 mu=0.5")
    a = ap.parse_args(argv)
    cfgj = json.load(open(a.config)) if a.config else {}
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.method}{('_' + a.tag) if a.tag else ''}_seed{a.seed}.json"
    path = os.path.join(a.out, name)
    if os.path.exists(path):
        print("exists, skipped:", path)
        return path
    train = dict(cfgj.get("train", {}))
    for kv in a.set:
        k, v = kv.split("=", 1)
        train[k] = type(getattr(fl.Config(), k))(v)
    cfg = fl.Config(method=a.method, seed=a.seed, **train)
    t0 = time.time()
    import fcntl                         # one process at a time in the memory-heavy preprocessing
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), ".load.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        region = build_region(a.data, cfgj.get("region", {}), cfgj.get("synthetic", {}))
    tr = fl.Trainer(region, cfg).run()
    res = tr.summary(test=True)
    res["wall_s"] = round(time.time() - t0, 1)
    res["data"] = a.data
    tmp = path + ".tmp"
    json.dump(res, open(tmp, "w"))
    os.replace(tmp, path)
    print("wrote", path, "test MAE", round(res["test"]["mae_all"], 4))
    return path


if __name__ == "__main__":
    main()
