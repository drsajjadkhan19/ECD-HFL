"""Extract the regional mainline sensors from one XTraffic monthly file.

Usage: python3 extract_month.py <monthly .npy> <traffident raw folder>
Source layout is [sensors, time, 3] in node_order order. Writes regions/<region>_<month>.npz (array traffic, float32 [T, N_region, 3], compressed, lossless) and appends one line to regions/extract_log.tsv.
Regions: orange = District 12 Orange County, eastbay = District 4 Alameda and Contra Costa,
la = District 7 Los Angeles County; mainline stations only (Type == Mainline).
Sensor order in each region file follows regions/<region>_sensors.csv.
"""
import os, sys, hashlib, time
import numpy as np, pandas as pd

src, raw = sys.argv[1], sys.argv[2]
out = os.path.join(raw, "regions"); os.makedirs(out, exist_ok=True)
meta = pd.read_csv(os.path.join(raw, "sensor_meta_feature.csv"), sep="\t", low_memory=False)
order = np.load(os.path.join(raw, "node_order.npy"))
pos = pd.Series(np.arange(len(order)), index=order)          # station_id -> column in the data arrays
regions = {"orange": (meta.District == 12) & (meta.County == "Orange"),
           "eastbay": (meta.District == 4) & meta.County.isin(["Alameda", "Contra Costa"]),
           "la": (meta.District == 7) & (meta.County == "Los Angeles")}
month = os.path.basename(src).replace(".npy", "")
t0 = time.time()
X = np.load(src, mmap_mode="r")
assert X.ndim == 3 and X.shape[0] == len(order) and X.shape[2] == 3, X.shape   # [sensors, time, 3]
for name, msk in regions.items():
    sub = meta[msk & (meta.Type == "Mainline")].copy()
    sub["col"] = pos.loc[sub.station_id].values
    sub = sub.sort_values(["Fwy Name", "Abs PM"]).reset_index(drop=True)
    sc = os.path.join(out, f"{name}_sensors.csv")
    if not os.path.exists(sc):
        sub.to_csv(sc, index=False)
    cols = pd.read_csv(sc)["col"].values
    A = np.ascontiguousarray(np.asarray(X[np.sort(cols)], dtype=np.float32)[np.argsort(np.argsort(cols))].transpose(1, 0, 2))
    np.savez_compressed(os.path.join(out, f"{name}_{month}.npz"), traffic=A)
    nan = float(np.isnan(A).mean()); zero = float((A == 0).mean())
    with np.errstate(all="ignore"):
        rng = [(float(np.nanmin(A[..., c])), float(np.nanmedian(A[..., c])), float(np.nanmax(A[..., c]))) for c in range(3)]
    line = f"{month}\t{name}\t{A.shape}\tnan={nan:.4f}\tzero={zero:.4f}\tch_min_med_max={rng}"
    print(line)
    with open(os.path.join(out, "extract_log.tsv"), "a") as fh:
        fh.write(line + "\n")
print(f"{month} done in {time.time() - t0:.0f} s, source shape {X.shape} dtype {X.dtype}")
