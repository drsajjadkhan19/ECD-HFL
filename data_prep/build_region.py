"""Build one processed regional file (the .npz format of ecdhfl/data.py) from the extracted months.

Usage: python3 build_region.py <region> <first_month> <last_month> <project_root>

Reads   02_data/raw/traffident/regions/<region>_2023_pXX.npz and <region>_sensors.csv
        02_data/raw/traffident/incidents_y2023.csv              (CHP incident log, tab separated)
        02_data/raw/noaa_weather/noaa_isd_2023_15stations.csv   (NOAA ISD global-hourly, 15 stations)
        02_data/raw/noaa_weather/noaa_stations.csv              (station coordinates read from the ISD files)
Writes  02_data/processed/<region>_2023_mFF-LL.npz              (data.py format, savez_compressed)
        02_data/processed/qc/<region>_2023_mFF-LL_*.csv/json      (QC log and small summaries for the data card)

Conventions
  time       5-minute steps in local time (America/Los_Angeles), as in PeMS and the CHP log
  missing    a step is missing for a sensor when any of its three channels is NaN in the source.
             Gaps of up to 12 steps (1 h) inside the series are filled by linear interpolation in time.
             Longer gaps and gaps at either end take the sensor's mean for that time of day and day type
             (weekday, or weekend and holiday). The mask keeps every filled step, and data.py excludes
             these steps from the metrics.
  incidents  CHP rows inside the sensors' bounding box plus 5 km and inside the months built.
             Type 0 collision (NoInj, UnknInj, 1141), 1 hazard or fire (Hazard, AHazard, Fire, CarFire),
             2 weather-related advisory (Other rows whose description names fog, chains, wind, flood,
             weather, slide or snow), 3 other. Severity 3 for SIG Alert, closure or 1144 descriptions,
             2 for UnknInj, 1141, Fire and CarFire, 1 otherwise. Missing or non-positive durations are
             set to 15 min, and durations are capped at 24 h.
  weather    the region's stations (noaa_stations.csv). METAR and SPECI reports (FM-15, FM-16) only.
             UTC times converted to local time and floored to the hour. Hourly means of temperature,
             visibility and wind speed, hourly precipitation as the largest 1-hour AA1 amount reported
             in the hour. Gaps of up to 3 h are carried forward, longer gaps take the station's median
             (0 mm for precipitation). A station whose 1-hour precipitation is missing in more than half
             of its hours takes the precipitation of the nearest station that reports it. A part-time
             station (temperature, visibility or wind missing in more than 30% of hours) is dropped.
             Each hour is held for its 12 five-minute steps.
"""
import os, sys, json, time
import numpy as np, pandas as pd

t_start = time.time()
region, m0, m1, root = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
raw = os.path.join(root, "02_data", "raw")
reg_dir = os.path.join(raw, "traffident", "regions")
out_dir = os.path.join(root, "02_data", "processed"); qc_dir = os.path.join(out_dir, "qc")
os.makedirs(qc_dir, exist_ok=True)
tag = f"{region}_2023_m{m0:02d}-{m1:02d}"
STEP, DAY, SHORT_GAP = 5, 288, 12
summary = {"region": region, "months": [m0, m1]}


def log(msg):
    print(f"[{time.time() - t_start:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ traffic, month by month into one array
sensors = pd.read_csv(os.path.join(reg_dir, f"{region}_sensors.csv"))
has_xy = (sensors.Lat.notna() & sensors.Lng.notna()).to_numpy()     # sensors without coordinates are dropped
summary["sensors_dropped_no_coordinates"] = sensors.loc[~has_xy, "station_id"].astype(int).tolist()
sensors = sensors[has_xy].reset_index(drop=True)
N = len(sensors)
start = pd.Timestamp(2023, m0, 1)
end = pd.Timestamp(2024, 1, 1) if m1 == 12 else pd.Timestamp(2023, m1 + 1, 1)
T = int((end - start) / pd.Timedelta(minutes=STEP))
traffic = np.empty((T, N, 3), np.float32)
missing = np.zeros((T, N), bool)
o, month_rows = 0, []
for m in range(m0, m1 + 1):
    a = np.load(os.path.join(reg_dir, f"{region}_2023_p{m:02d}.npz"))["traffic"]
    assert a.shape[1:] == (len(has_xy), 3) and o + len(a) <= T, a.shape
    a = a[:, has_xy] if not has_xy.all() else a
    blk = traffic[o:o + len(a)]
    blk[:] = a
    miss_m = np.isnan(blk).any(-1)
    blk[miss_m] = np.nan
    missing[o:o + len(a)] = miss_m
    month_rows.append({"month": m, "steps": len(a), "missing_rate": float(miss_m.mean()),
                       "sensors_all_missing": int(miss_m.all(0).sum())})
    o += len(a)
    del a, blk, miss_m
assert o == T, (o, T)
D = T // DAY
assert D * DAY == T
times = pd.date_range(start, periods=T, freq=f"{STEP}min")
log(f"traffic {traffic.shape}, missing rate {missing.mean():.4f}")

fed = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
                      "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10", "2023-11-23", "2023-12-25"])
holiday = np.asarray(times.normalize().isin(fed))
days = pd.date_range(start, periods=D, freq="D")
offday = np.asarray((days.dayofweek >= 5) | days.isin(fed))           # [D] weekend or holiday
key = np.repeat(offday.astype(int), DAY) * DAY + np.tile(np.arange(DAY), D)   # [T] day type x time of day

# ------------------------------------------------------------------ gap filling
# profile[k, i, c]: mean of observed values for key k (576 keys), from day-by-day sums (no large copies)
psum = np.zeros((2 * DAY, N, 3)); pcnt = np.zeros((2 * DAY, N, 1))
for d in range(D):
    blk = traffic[d * DAY:(d + 1) * DAY].astype(np.float64)
    ok = ~missing[d * DAY:(d + 1) * DAY]
    k0 = int(offday[d]) * DAY
    psum[k0:k0 + DAY] += np.where(ok[..., None], blk, 0.0)
    pcnt[k0:k0 + DAY] += ok[..., None]
glob_prof = psum.sum(1) / np.maximum(pcnt.sum(1), 1)                  # [576, 3] region profile
profile = np.where(pcnt > 0, psum / np.maximum(pcnt, 1), glob_prof[:, None, :]).astype(np.float32)
n_short = n_long = 0
for i in np.nonzero(missing.any(0))[0]:
    bad = missing[:, i]
    idx = np.nonzero(bad)[0]
    gidx = np.nonzero(~bad)[0]
    run = np.cumsum(np.r_[1, np.diff(idx) > 1]) - 1
    r_start = idx[np.r_[0, np.nonzero(np.diff(idx) > 1)[0] + 1]]
    r_end = idx[np.r_[np.nonzero(np.diff(idx) > 1)[0], len(idx) - 1]]
    long_run = (r_end - r_start + 1 > SHORT_GAP) | (r_start == 0) | (r_end == T - 1)
    if len(gidx) == 0:
        long_run[:] = True
    lp = long_run[run]
    for c in range(3):
        x = traffic[:, i, c]
        if (~lp).any():
            x[idx[~lp]] = np.interp(idx[~lp], gidx, x[gidx])
        x[idx[lp]] = profile[key[idx[lp]], i, c]
    n_short += int((~lp).sum()); n_long += int(lp.sum())
assert not any(np.isnan(traffic[d * DAY:(d + 1) * DAY]).any() for d in range(D))
summary.update(T=int(T), N=int(N), start=str(start), end=str(end), missing_rate=float(missing.mean()),
               sensors_with_missing=int(missing.any(0).sum()), filled_interp_steps=n_short,
               filled_profile_steps=n_long, sensors_never_observed=int(missing.all(0).sum()))
log(f"gaps filled: {n_short} interpolated, {n_long} from profile")

lat, lon = sensors["Lat"].to_numpy(float), sensors["Lng"].to_numpy(float)
pad_lat, pad_lon = 5 / 110.57, 5 / (111.32 * np.cos(np.radians(lat.mean())))
box = (lat.min() - pad_lat, lat.max() + pad_lat, lon.min() - pad_lon, lon.max() + pad_lon)
summary["bbox"] = [round(float(b), 5) for b in box]
summary["freeways"] = int(sensors["Fwy"].nunique())
obs = ~missing[::7]                                                     # every 7th step (35 min), all sensors
for c, nm in enumerate(["flow", "occupancy", "speed"]):
    v = traffic[::7, :, c][obs]
    summary[nm] = {"mean": float(v.mean()), "p05": float(np.percentile(v, 5)),
                   "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
    del v

# ------------------------------------------------------------------ incidents
inc = pd.read_csv(os.path.join(raw, "traffident", "incidents_y2023.csv"), sep="\t", low_memory=False)
n_raw = len(inc)
inc["Latitude"] = pd.to_numeric(inc["Latitude"], errors="coerce")
inc["Longitude"] = pd.to_numeric(inc["Longitude"], errors="coerce")
inc["t"] = pd.to_datetime(inc["dt"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
inc = inc[inc.Latitude.between(box[0], box[1]) & inc.Longitude.between(box[2], box[3])
          & inc.t.notna() & (inc.t >= start) & (inc.t < end)].reset_index(drop=True)
dur = pd.to_numeric(inc["duration"], errors="coerce")
summary["incident_duration_imputed"] = int((dur.isna() | (dur <= 0)).sum())
dur = dur.where(dur > 0, 15.0).fillna(15.0).clip(upper=1440.0).to_numpy()
desc = inc["DESCRIPTION"].fillna("").str.upper()
typ = inc["Type"].fillna("")
wx_words = "FOG|CHAINS|WIND|FLOOD|WEATHER|SLIDE|SNOW"
itype = np.full(len(inc), 3, np.int64)
itype[typ.isin(["Hazard", "AHazard", "Fire", "CarFire"]).to_numpy()] = 1
itype[(typ == "Other").to_numpy() & desc.str.contains(wx_words).to_numpy()] = 2
itype[typ.isin(["NoInj", "UnknInj", "1141"]).to_numpy()] = 0
sev = np.ones(len(inc))
sev[typ.isin(["UnknInj", "1141", "Fire", "CarFire"]).to_numpy()] = 2.0
sev[desc.str.contains("SIG ALERT|CLOSURE|1144").to_numpy()] = 3.0
s_idx = ((inc.t - start) / pd.Timedelta(minutes=STEP)).astype(np.int64).to_numpy()
e_idx = np.minimum(s_idx + np.ceil(dur / STEP).astype(np.int64) - 1, T - 1)
names = ["collision", "hazard", "weather", "other"]
summary["incidents"] = {"log_rows_2023": int(n_raw), "in_region": int(len(inc)),
                        **{n: int((itype == k).sum()) for k, n in enumerate(names)},
                        "severity3": int((sev == 3).sum()), "duration_median_min": float(np.median(dur))}
log(f"incidents {summary['incidents']}")

# ------------------------------------------------------------------ weather
st = pd.read_csv(os.path.join(raw, "noaa_weather", "noaa_stations.csv"), dtype={"station": str})
st = st[st.region == region].reset_index(drop=True)
wx_raw = pd.read_csv(os.environ.get("WX_CSV", os.path.join(raw, "noaa_weather", "noaa_isd_2023_15stations.csv")), dtype=str)
wx_raw = wx_raw[wx_raw.REPORT_TYPE.isin(["FM-15", "FM-16"])]


def field(s, k, scale, miss):
    v = pd.to_numeric(s.fillna("").str.split(",").str[k], errors="coerce")
    return v.where(v != miss) / scale


hours = pd.date_range(start, end, freq="h", inclusive="left")
hi = ((times - start) / pd.Timedelta(hours=1)).astype(np.int64)
wx_rows, hourly = [], []
for j, sid in enumerate(st.station):
    w = wx_raw[wx_raw.STATION == sid].copy()
    w["t"] = (pd.to_datetime(w.DATE).dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles")
              .dt.tz_localize(None).dt.floor("h"))
    w["tmp"] = field(w.TMP, 0, 10.0, 9999)
    w["vis"] = field(w.VIS, 0, 1000.0, 999999)
    w["wnd"] = field(w.WND, 3, 10.0, 9999)
    w["pr"] = field(w.AA1, 1, 10.0, 9999).where(field(w.AA1, 0, 1.0, 99) == 1)
    h = w.groupby("t").agg(tmp=("tmp", "mean"), vis=("vis", "mean"), wnd=("wnd", "mean"), pr=("pr", "max"))
    h = h.reindex(hours)
    gap = {k: round(float(h[k].isna().mean()), 4) for k in ["tmp", "vis", "wnd", "pr"]}
    h[["tmp", "vis", "wnd"]] = h[["tmp", "vis", "wnd"]].ffill(limit=3)
    no_pr = bool(h.pr.isna().mean() > 0.5)          # 1-hour amounts missing in most hours
    h = h.fillna({"tmp": h.tmp.median(), "vis": h.vis.median(), "wnd": h.wnd.median(), "pr": 0.0})
    hourly.append(h)
    wx_rows.append({"station": sid, "call": st.call[j], "reports": int(len(w)), "hourly_gap": gap,
                    "reports_precipitation": not no_pr})
# a part-time station (temperature, visibility or wind missing in more than 30% of hours) is dropped
keep = np.array([max(r["hourly_gap"][k] for k in ["tmp", "vis", "wnd"]) <= 0.3 for r in wx_rows])
summary["weather_dropped"] = [dict(r, reason="hourly gap above 30%") for r, k in zip(wx_rows, keep) if not k]
st = st[keep].reset_index(drop=True)
hourly = [h for h, k in zip(hourly, keep) if k]
wx_rows = [r for r, k in zip(wx_rows, keep) if k]
wx = np.zeros((T, len(st), 4), np.float32)
# a station with 1-hour precipitation (AA1) missing in more than half of its hours takes the hourly
# precipitation of the nearest station of the region that reports it
has_pr = np.array([r["reports_precipitation"] for r in wx_rows])
skm = np.c_[st.lon.to_numpy() * 111.32 * np.cos(np.radians(st.lat.mean())), st.lat.to_numpy() * 110.57]
for j, h in enumerate(hourly):
    if not has_pr[j]:
        dj = np.where(has_pr, np.hypot(*(skm - skm[j]).T), np.inf)
        donor = int(np.argmin(dj))
        h["pr"] = hourly[donor]["pr"].to_numpy()
        wx_rows[j]["precipitation_from"] = st.call[donor]
    wx[:, j, :] = h[["pr", "vis", "wnd", "tmp"]].to_numpy(np.float32)[hi]
    wx_rows[j].update(rain_hours=int((h.pr > 0).sum()), precip_total_mm=round(float(h.pr.sum()), 1),
                      tmp_mean=round(float(h.tmp.mean()), 2), wind_mean=round(float(h.wnd.mean()), 2),
                      vis_p05_km=round(float(h.vis.quantile(0.05)), 2))
summary["weather"] = wx_rows
log("weather " + ", ".join(f"{r['call']} rain {r['rain_hours']} h {r['precip_total_mm']} mm" for r in wx_rows))

# ------------------------------------------------------------------ small summaries for the data card and EDA
pd.DataFrame(month_rows).to_csv(os.path.join(qc_dir, f"{tag}_months.csv"), index=False)
spd_prof = psum[..., 2] / np.maximum(pcnt[..., 0], 1)                     # [576, N] observed-mean speed
w_s = pcnt[..., 0]
pd.DataFrame({"tod_min": np.arange(DAY) * STEP,
              "speed_weekday": (spd_prof[:DAY] * w_s[:DAY]).sum(1) / np.maximum(w_s[:DAY].sum(1), 1),
              "speed_offday": (spd_prof[DAY:] * w_s[DAY:]).sum(1) / np.maximum(w_s[DAY:].sum(1), 1),
              "flow_weekday": psum[:DAY, :, 0].sum(1) / np.maximum(pcnt[:DAY, :, 0].sum(1), 1)}
             ).to_csv(os.path.join(qc_dir, f"{tag}_tod.csv"), index=False)

# incident event study: speed anomaly (speed minus its day-type and time-of-day mean) at sensors within
# 1 km of each incident, 1 h before to 3 h after the report; placebo = same sensors one week earlier
x_km = (lon - lon.mean()) * 111.32 * np.cos(np.radians(lat.mean())); y_km = (lat - lat.mean()) * 110.57
ix = (inc.Longitude.to_numpy() - lon.mean()) * 111.32 * np.cos(np.radians(lat.mean()))
iy = (inc.Latitude.to_numpy() - lat.mean()) * 110.57
pi, ps = [], []
for c0 in range(0, len(inc), 4000):
    dd = np.hypot(ix[c0:c0 + 4000, None] - x_km[None], iy[c0:c0 + 4000, None] - y_km[None])
    a, b = np.nonzero(dd <= 1.0); pi.append(a + c0); ps.append(b)
pi = np.concatenate(pi) if pi else np.zeros(0, np.int64)
ps = np.concatenate(ps) if ps else np.zeros(0, np.int64)
off = np.arange(-12, 37)
rows = []
for shift, lab in [(0, "event"), (-7 * DAY, "placebo_week_before")]:
    s1 = np.zeros((4, len(off))); s2 = np.zeros((4, len(off))); cnt = np.zeros((4, len(off))); npair = np.zeros(4)
    for c0 in range(0, len(pi), 50000):                                  # chunks keep memory small
        cp, cs = pi[c0:c0 + 50000], ps[c0:c0 + 50000]
        tt = s_idx[cp][:, None] + shift + off[None]
        okp = (tt.min(1) >= 0) & (tt.max(1) < T)
        tt, ss, tp = tt[okp], cs[okp], itype[cp[okp]]
        an = (traffic[tt, ss[:, None], 2] - profile[key[tt], ss[:, None], 2]).astype(np.float64)
        ok = ~missing[tt, ss[:, None]]
        for k in range(4):
            m = tp == k
            npair[k] += m.sum()
            s1[k] += np.where(ok[m], an[m], 0).sum(0); s2[k] += np.where(ok[m], an[m] ** 2, 0).sum(0)
            cnt[k] += ok[m].sum(0)
    for k, nm in enumerate(names):
        if npair[k] == 0:
            continue
        mu_ = s1[k] / np.maximum(cnt[k], 1)
        sd_ = np.sqrt(np.maximum(s2[k] / np.maximum(cnt[k], 1) - mu_ ** 2, 0))
        for q, dt_ in enumerate(off):
            rows.append({"series": lab, "type": nm, "offset_min": int(dt_ * STEP), "pairs": int(npair[k]),
                         "anomaly_mph": float(mu_[q]), "se": float(sd_[q] / np.sqrt(max(cnt[k, q], 1)))})
pd.DataFrame(rows).to_csv(os.path.join(qc_dir, f"{tag}_incident_event.csv"), index=False)
summary["incident_sensor_pairs_1km"] = int(len(pi))

# rain: speed anomaly by the hourly precipitation at each sensor's nearest station, day by day
sx = (st.lon.to_numpy() - lon.mean()) * 111.32 * np.cos(np.radians(lat.mean()))
sy = (st.lat.to_numpy() - lat.mean()) * 110.57
near = np.argmin(np.hypot(x_km[:, None] - sx[None], y_km[:, None] - sy[None]), 1)
bins = [(-1, 0.0, "dry"), (0.0, 1.0, "light (0 to 1 mm/h)"), (1.0, 1e9, "moderate or heavy (>= 1 mm/h)")]
acc = {b[2]: [0.0, 0.0, 0] for b in bins}
peak = np.isin(np.arange(DAY), np.r_[7 * 12:10 * 12, 15 * 12:19 * 12])
acc_pk = {b[2]: [0.0, 0.0, 0] for b in bins}
for d in range(D):
    sl = slice(d * DAY, (d + 1) * DAY)
    an = traffic[sl, :, 2] - profile[key[sl][:, None], np.arange(N)[None], 2]
    pr = wx[sl][:, near, 0]
    ok = ~missing[sl]
    for lo_, hi_, nm in bins:
        m = ok & (pr > lo_) & (pr <= hi_)
        acc[nm][0] += float(an[m].sum()); acc[nm][1] += float((an[m] ** 2).sum()); acc[nm][2] += int(m.sum())
        m2 = m & peak[:, None]
        acc_pk[nm][0] += float(an[m2].sum()); acc_pk[nm][1] += float((an[m2] ** 2).sum()); acc_pk[nm][2] += int(m2.sum())
rr = []
for lab, A in [("all_hours", acc), ("peak_hours", acc_pk)]:
    for nm, (s1, s2, n) in A.items():
        mu_ = s1 / max(n, 1)
        rr.append({"hours": lab, "precip": nm, "sensor_steps": n, "anomaly_mph": mu_,
                   "sd": float(np.sqrt(max(s2 / max(n, 1) - mu_ ** 2, 0)))})
pd.DataFrame(rr).to_csv(os.path.join(qc_dir, f"{tag}_rain.csv"), index=False)
log("summaries written")

# ------------------------------------------------------------------ save
t_minutes = ((times - pd.Timestamp(1970, 1, 1)) / pd.Timedelta(minutes=1)).astype(np.int64)
out = dict(traffic=traffic, missing=missing, t_minutes=np.asarray(t_minutes), holiday=holiday,
           lat=lat, lon=lon, sensor_id=sensors["station_id"].to_numpy(np.int64),
           inc_start=s_idx, inc_end=e_idx, inc_lat=inc.Latitude.to_numpy(float), inc_lon=inc.Longitude.to_numpy(float),
           inc_type=itype, inc_sev=sev, wx=wx, wx_lat=st.lat.to_numpy(float), wx_lon=st.lon.to_numpy(float))
path = os.path.join(out_dir, f"{tag}.npz")
# a standard .npz (zip of .npy files, deflate level 1: lossless, about three times faster than savez_compressed)
import zipfile
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
    for k, v in out.items():
        with zf.open(k + ".npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, np.asanyarray(v), allow_pickle=False)
summary["npz_bytes"] = os.path.getsize(path)
summary["seconds"] = round(time.time() - t_start, 1)
json.dump(summary, open(os.path.join(qc_dir, f"{tag}_summary.json"), "w"), indent=1)
log(f"saved {path} ({summary['npz_bytes'] / 1e6:.0f} MB)")
