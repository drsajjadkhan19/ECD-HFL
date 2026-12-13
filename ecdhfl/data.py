"""Data layer: processed-data format, synthetic generator, hierarchy, windows.

Processed regional file (one .npz per region, written in Phase 2)
-----------------------------------------------------------------
required arrays
    traffic     float32 [T, N, 3]  flow (veh/5 min), occupancy (0-1), speed (mph), gaps imputed
    missing     bool    [T, N]     True where the original reading was missing (excluded from metrics)
    t_minutes   int64   [T]        minutes since 1970-01-01 in local time (America/Los_Angeles)
    holiday     bool    [T]        US federal holiday flag
    lat, lon    float64 [N]        sensor coordinates
    sensor_id   int64   [N]
    inc_start, inc_end  int64 [I]  first and last 5-min index of each incident (inclusive)
    inc_lat, inc_lon    float64 [I]
    inc_type    int64   [I]        0 collision, 1 hazard or obstruction, 2 weather-related advisory, 3 other
    inc_sev     float64 [I]        severity proxy >= 0 (for example lanes affected, or 1 when unknown)
    wx          float32 [T, S, 4]  hourly weather held for 12 steps: precipitation (mm/h), visibility (km),
                                   wind speed (m/s), air temperature (deg C)
    wx_lat, wx_lon  float64 [S]    station coordinates
"""
import numpy as np

STEP_MIN = 5
REQUIRED = ("traffic", "missing", "t_minutes", "holiday", "lat", "lon", "sensor_id",
            "inc_start", "inc_end", "inc_lat", "inc_lon", "inc_type", "inc_sev", "wx", "wx_lat", "wx_lon")
N_INC_TYPES = 4


def load_npz(path):
    raw = np.load(path, allow_pickle=False)
    missing = [k for k in REQUIRED if k not in raw.files]
    if missing:
        raise ValueError(f"{path} lacks arrays {missing}")
    d = {k: raw[k] for k in raw.files}
    T, N, C = d["traffic"].shape
    assert C == 3 and d["missing"].shape == (T, N) and d["t_minutes"].shape == (T,)
    assert d["wx"].shape[0] == T and d["wx"].shape[2] == 4
    return d


def save_npz(path, d):
    np.savez_compressed(path, **d)


# ------------------------------------------------------------------ geometry
def to_km(lat, lon, lat0=None, lon0=None):
    lat0 = np.mean(lat) if lat0 is None else lat0
    lon0 = np.mean(lon) if lon0 is None else lon0
    x = (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * 110.57
    return np.stack([x, y], axis=-1)


def kmeans(X, k, rng, iters=100):
    """Plain k-means with k-means++ seeding. Returns labels and centres."""
    n = X.shape[0]
    C = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[rng.choice(n, p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C


def build_hierarchy(lat, lon, sensors_per_edge, n_fogs, seed=0):
    """Edges by k-means on sensor positions, fogs by k-means on edge centres.

    Returns edge_of [N], fog_of_edge [E] and the edge centres in km.
    """
    rng = np.random.default_rng(seed)
    xy = to_km(lat, lon)
    E = max(1, int(round(len(lat) / sensors_per_edge)))
    edge_of, ec = kmeans(xy, E, rng)
    used = np.unique(edge_of)                          # drop empty clusters, relabel 0..E-1
    remap = -np.ones(E, int); remap[used] = np.arange(len(used))
    edge_of = remap[edge_of]; ec = ec[used]
    fog_of_edge, _ = kmeans(ec, min(n_fogs, len(ec)), rng)
    usedf = np.unique(fog_of_edge)
    rf = -np.ones(fog_of_edge.max() + 1, int); rf[usedf] = np.arange(len(usedf))
    return edge_of, rf[fog_of_edge], ec


# ------------------------------------------------------------------ features
def calendar(t_minutes, holiday):
    """[T,5]: sin/cos time of day, sin/cos day of week, holiday flag."""
    tod = (t_minutes % 1440) / 1440.0
    dow = ((t_minutes // 1440) + 3) % 7 / 7.0          # 1970-01-01 was a Thursday (index 3, Monday = 0)
    return np.stack([np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
                     np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow), holiday.astype(float)], -1).astype(np.float32)


def incident_activity(d, xy_targets, radius_km):
    """Active-incident features for each target point (edges or sensors).

    Returns counts [T, M, 4] (incidents of each type within radius_km of target m)
    and max severity [T, M].
    """
    T = d["traffic"].shape[0]
    lat0, lon0 = np.mean(d["lat"]), np.mean(d["lon"])
    ixy = to_km(d["inc_lat"], d["inc_lon"], lat0, lon0)
    M = xy_targets.shape[0]
    cnt = np.zeros((T, M, N_INC_TYPES), np.float32)
    sev = np.zeros((T, M), np.float32)
    near = np.sqrt(((ixy[:, None, :] - xy_targets[None]) ** 2).sum(-1)) <= radius_km   # [I, M]
    for j in np.nonzero(near.any(1))[0]:
        s, e = int(max(d["inc_start"][j], 0)), int(min(d["inc_end"][j], T - 1))
        if e < s:
            continue
        ms = np.nonzero(near[j])[0]
        cnt[s:e + 1, ms, int(d["inc_type"][j])] += 1.0
        sev[s:e + 1, ms] = np.maximum(sev[s:e + 1, ms], float(d["inc_sev"][j]))
    return cnt, sev


def edge_exogenous(d, edge_of, radius_km=2.0):
    """Fog-exclusive exogenous vector z_e(t) for every edge: [T, E, 14] float32.

    Features: log1p incident counts by type within radius_km of any sensor of the edge (4),
    max severity (1), weather at the station nearest to the edge centre (4, standardised
    with training-free global constants), calendar (5).
    """
    lat0, lon0 = np.mean(d["lat"]), np.mean(d["lon"])
    sxy = to_km(d["lat"], d["lon"], lat0, lon0)
    E = edge_of.max() + 1
    T = d["traffic"].shape[0]
    cnt = np.zeros((T, E, N_INC_TYPES), np.float32); sev = np.zeros((T, E), np.float32)
    ixy = to_km(d["inc_lat"], d["inc_lon"], lat0, lon0)
    for e in range(E):                                   # an incident counts if it is near any sensor of e
        dist = np.sqrt(((ixy[:, None, :] - sxy[edge_of == e][None]) ** 2).sum(-1)).min(1)
        for j in np.nonzero(dist <= radius_km)[0]:
            s, t1 = int(max(d["inc_start"][j], 0)), int(min(d["inc_end"][j], T - 1))
            if t1 >= s:
                cnt[s:t1 + 1, e, int(d["inc_type"][j])] += 1.0
                sev[s:t1 + 1, e] = np.maximum(sev[s:t1 + 1, e], float(d["inc_sev"][j]))
    ec = np.array([sxy[edge_of == e].mean(0) for e in range(E)])
    wxy = to_km(d["wx_lat"], d["wx_lon"], lat0, lon0)
    nearest = np.argmin(((ec[:, None, :] - wxy[None]) ** 2).sum(-1), axis=1)
    wx = d["wx"][:, nearest, :].astype(np.float32)        # [T,E,4]
    wx = (wx - np.array([0.5, 12.0, 3.0, 15.0], np.float32)) / np.array([2.0, 5.0, 3.0, 8.0], np.float32)
    cal = np.repeat(calendar(d["t_minutes"], d["holiday"])[:, None, :], E, axis=1)
    return np.concatenate([np.log1p(cnt), sev[..., None], wx, cal], axis=-1).astype(np.float32)


def sensor_incident_mask(d, radius_km=2.0, horizon=12):
    """[T, N] True when an incident is active within radius_km of the sensor in (t, t+horizon]."""
    lat0, lon0 = np.mean(d["lat"]), np.mean(d["lon"])
    sxy = to_km(d["lat"], d["lon"], lat0, lon0)
    ixy = to_km(d["inc_lat"], d["inc_lon"], lat0, lon0)
    T, N = d["traffic"].shape[:2]
    act = np.zeros((T, N), bool)
    for a in range(0, len(ixy), 4096):                   # chunks keep the distance matrix small
        near = np.sqrt(((ixy[a:a + 4096, None, :] - sxy[None]) ** 2).sum(-1)) <= radius_km
        for j in np.nonzero(near.any(1))[0]:
            s, e = int(max(d["inc_start"][a + j], 0)), int(min(d["inc_end"][a + j], T - 1))
            if e >= s:
                act[s:e + 1, near[j]] = True
    out = np.zeros((T, N), bool)
    for k in range(1, horizon + 1):                      # any activity in (t, t+horizon]
        out[:-k] |= act[k:]
    return out


# ------------------------------------------------------------------ dataset
class Region:
    """Normalised arrays and window gathering for one region and one hierarchy."""

    def __init__(self, d, sensors_per_edge=30, n_fogs=3, P=12, Q=12, split=(0.7, 0.1),
                 radius_km=2.0, hier_seed=0, dtype=np.float32):
        self.d, self.P, self.Q = d, P, Q
        traffic = d["traffic"]                                                       # float32, not copied
        T, N, _ = traffic.shape
        self.T, self.N = T, N
        self.edge_of, self.fog_of_edge, self.edge_xy = build_hierarchy(d["lat"], d["lon"], sensors_per_edge, n_fogs, hier_seed)
        self.E = int(self.edge_of.max() + 1); self.F = int(self.fog_of_edge.max() + 1)
        self.fog_of = self.fog_of_edge[self.edge_of]
        n_tr, n_va = int(split[0] * T), int(split[1] * T)
        self.bounds = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, T)}
        tr = slice(0, n_tr)
        # sensor-local normalisation (each sensor uses only its own training data); float64 sums by chunks
        s1 = np.zeros((N, 3)); s2 = np.zeros((N, 3))
        for a in range(0, n_tr, 8192):
            blk = traffic[a:min(a + 8192, n_tr)].astype(np.float64)
            s1 += blk.sum(0); s2 += (blk ** 2).sum(0)
        self.mu = s1 / n_tr; self.sd = np.sqrt(np.maximum(s2 / n_tr - self.mu ** 2, 0)) + 1e-6     # [N,3]
        self.x = np.empty((T, N, 3), dtype)
        for a in range(0, T, 8192):
            self.x[a:a + 8192] = ((traffic[a:a + 8192] - self.mu) / self.sd).astype(dtype)
        # edge means, normalised with edge statistics
        em = np.empty((T, self.E, 3))                                                 # [T,E,3]
        for e in range(self.E):
            em[:, e, :] = traffic[:, self.edge_of == e, :].mean(1, dtype=np.float64)
        self.emu = em[tr].mean(0); self.esd = em[tr].std(0) + 1e-6
        self.xe = ((em - self.emu) / self.esd).astype(dtype)                         # [T,E,3]
        del em
        self.cal = calendar(d["t_minutes"], d["holiday"]).astype(dtype)               # [T,5]
        self.z = edge_exogenous(d, self.edge_of, radius_km).astype(dtype)             # [T,E,14]
        self.missing = d["missing"]
        self.inc_mask = sensor_incident_mask(d, radius_km, Q)
        self.du = 3 + self.cal.shape[1]; self.dz = self.z.shape[2]
        self.n_i = np.full(N, 1.0)                                                    # equal samples per sensor
        self.dtype = dtype

    # valid forecast origins t of a split: window [t-P+1, t], targets [t+1, t+Q] inside the split
    def origins(self, split, stride=1):
        lo, hi = self.bounds[split]
        return np.arange(lo + self.P - 1, hi - self.Q, stride)

    def _win(self, t):   # t: [...] -> [..., P] time indices
        return t[..., None] + np.arange(-self.P + 1, 1)

    def client_batch(self, t_edge):
        """t_edge [E,B] -> X [N,B,P,du], Y [N,B,Q] (each sensor uses its edge's time stamps)."""
        t = t_edge[self.edge_of]                                       # [N,B]
        w = self._win(t)                                               # [N,B,P]
        ar = np.arange(self.N)[:, None, None]
        X = np.concatenate([self.x[w, ar, :], self.cal[w]], axis=-1)
        ty = t[..., None] + np.arange(1, self.Q + 1)
        Y = self.x[ty, np.arange(self.N)[:, None, None], 2]
        return X, Y

    def edge_batch(self, t_edge, edges):
        """Edge-mean windows for the listed edges: X [len,B,P,du], Y [len,B,Q]."""
        t = t_edge
        w = self._win(t)
        ar = np.asarray(edges)[:, None, None]
        X = np.concatenate([self.xe[w, ar, :], self.cal[w]], axis=-1)
        ty = t[..., None] + np.arange(1, self.Q + 1)
        Y = self.xe[ty, ar, 2]
        return X, Y

    def exo_batch(self, t_edge, edges):
        """Encoder input for the listed edges: [len,B,P*dz]."""
        w = self._win(t_edge)
        ar = np.asarray(edges)[:, None, None]
        v = self.z[w, ar, :]
        return v.reshape(v.shape[0], v.shape[1], -1)

    def denorm_speed(self, y, sensors):
        return y * self.sd[sensors, 2][:, None, None] + self.mu[sensors, 2][:, None, None]


# ------------------------------------------------------------------ synthetic data
def make_synthetic(n_sensors=120, n_days=28, n_wx=4, seed=0, inc_per_day=6.0, rain_per_week=1.5,
                   start_minutes=27_876_960):
    """Synthetic region in the processed format. Default start is 2023-01-02 00:00 (a Monday).

    Speeds have weekday rush hours, regional rain events that slow traffic, and incidents
    whose slowdown spreads upstream over time. Incidents and rain are recorded only in the
    fog-side arrays, so a sensor cannot see them before their effect reaches it.
    """
    rng = np.random.default_rng(seed)
    T = n_days * 288
    tmin = start_minutes + STEP_MIN * np.arange(T, dtype=np.int64)
    tod_h = (tmin % 1440) / 60.0
    dow = ((tmin // 1440) + 3) % 7
    weekday = dow < 5
    holiday = np.zeros(T, bool)
    # sensors along 4 corridors in a 40 km square
    lat0, lon0 = 33.75, -117.85
    corr = rng.integers(0, 4, n_sensors)
    s = rng.uniform(0, 40, n_sensors)
    ang = np.array([0.0, np.pi / 2, np.pi / 4, -np.pi / 4])[corr]
    off = np.array([[-15, 0], [0, -15], [-14, -14], [-14, 14]])[corr]
    x = off[:, 0] + s * np.cos(ang) + rng.normal(0, 0.3, n_sensors)
    y = off[:, 1] + s * np.sin(ang) + rng.normal(0, 0.3, n_sensors)
    lat = lat0 + y / 110.57; lon = lon0 + x / (111.32 * np.cos(np.radians(lat0)))
    xy = np.stack([x, y], -1)
    vfree = rng.uniform(62, 70, n_sensors)
    a_am = rng.uniform(8, 28, n_sensors); a_pm = rng.uniform(10, 32, n_sensors)
    rush = (np.exp(-((tod_h - 8.0) / 1.0) ** 2)[:, None] * a_am + np.exp(-((tod_h - 17.5) / 1.3) ** 2)[:, None] * a_pm)
    rush *= np.where(weekday, 1.0, 0.3)[:, None]
    # weather: rain events with spatial extent
    wxy = np.array([[-10, -10], [10, -10], [-10, 10], [10, 10]], float)[:n_wx] + rng.normal(0, 2, (n_wx, 2))
    rain_field = np.zeros((T, n_sensors)); rain_st = np.zeros((T, n_wx))
    for _ in range(rng.poisson(rain_per_week * n_days / 7)):
        t0 = rng.integers(0, T); dur = rng.integers(36, 144); inten = rng.uniform(1, 8)
        c = rng.uniform(-20, 20, 2); rad = rng.uniform(15, 30)
        prof = np.zeros(T); prof[t0:t0 + dur] = inten * np.sin(np.linspace(0, np.pi, len(prof[t0:t0 + dur])))
        rain_field += prof[:, None] * np.exp(-((xy - c) ** 2).sum(1) / rad ** 2)[None]
        rain_st += prof[:, None] * np.exp(-((wxy - c) ** 2).sum(1) / rad ** 2)[None]
    # incidents: slowdown spreads from the incident point at queue speed, then recovers
    n_inc = rng.poisson(inc_per_day * n_days)
    inc_start = rng.integers(0, T - 30, n_inc)
    inc_dur = np.clip(rng.lognormal(np.log(10), 0.5, n_inc).astype(int), 3, 48)
    inc_end = np.minimum(inc_start + inc_dur, T - 1)
    pick = rng.integers(0, n_sensors, n_inc)
    ixy = xy[pick] + rng.normal(0, 0.2, (n_inc, 2))
    raining = rain_field[inc_start, pick] > 1.0
    p_type = np.where(raining[:, None], [[0.45, 0.25, 0.25, 0.05]], [[0.6, 0.3, 0.02, 0.08]])
    inc_type = np.array([rng.choice(4, p=pp) for pp in p_type])
    inc_sev = rng.integers(1, 4, n_inc).astype(float)
    inc_drop = np.zeros((T, n_sensors))
    for j in range(n_inc):
        dist = np.sqrt(((xy - ixy[j]) ** 2).sum(1))
        affected = np.nonzero(dist < 4.0)[0]
        for i in affected:
            delay = int(dist[i] / 0.5)                     # 0.5 km per 5 min upstream queue growth
            a = inc_start[j] + delay; b = inc_end[j] + 4 + delay // 2
            if a >= T:
                continue
            amp = 7.0 * inc_sev[j] * np.exp(-dist[i] / 2.0)
            ramp = np.minimum(1.0, (np.arange(a, min(b, T)) - a + 1) / 3.0)
            inc_drop[a:min(b, T), i] = np.maximum(inc_drop[a:min(b, T), i], amp * ramp)
    noise = np.zeros((T, n_sensors)); e = rng.normal(0, 1.2, (T, n_sensors))
    for t in range(1, T):
        noise[t] = 0.8 * noise[t - 1] + e[t]
    speed = vfree - rush * (1 + 0.05 * rain_field) - 1.6 * rain_field - inc_drop + noise
    speed = np.clip(speed, 5, 75)
    ratio = speed / vfree
    occ = np.clip(0.04 + 0.3 * (1 - ratio) + rng.normal(0, 0.01, speed.shape), 0.005, 0.9)
    flow = np.clip(occ * speed * 4.0 + rng.normal(0, 3, speed.shape), 0, None)
    traffic = np.stack([flow, occ, speed], -1).astype(np.float32)
    missing = rng.random((T, n_sensors)) < 0.01
    wx = np.zeros((T, n_wx, 4), np.float32)
    wx[..., 0] = np.maximum(rain_st + rng.normal(0, 0.1, rain_st.shape), 0)
    wx[..., 1] = np.clip(16 - 1.5 * rain_st + rng.normal(0, 0.5, rain_st.shape), 0.2, 16)
    wx[..., 2] = np.abs(3 + 0.4 * rain_st + rng.normal(0, 1, rain_st.shape))
    wx[..., 3] = 14 + 6 * np.sin(2 * np.pi * (tod_h - 9) / 24)[:, None] - 0.5 * rain_st
    hold = (np.arange(T) // 12) * 12                       # hourly reports held for 12 steps
    wx = wx[hold]
    return {"traffic": traffic, "missing": missing, "t_minutes": tmin, "holiday": holiday,
            "lat": lat, "lon": lon, "sensor_id": np.arange(n_sensors, dtype=np.int64),
            "inc_start": inc_start.astype(np.int64), "inc_end": inc_end.astype(np.int64),
            "inc_lat": lat0 + ixy[:, 1] / 110.57, "inc_lon": lon0 + ixy[:, 0] / (111.32 * np.cos(np.radians(lat0))),
            "inc_type": inc_type.astype(np.int64), "inc_sev": inc_sev, "wx": wx,
            "wx_lat": lat0 + wxy[:, 1] / 110.57, "wx_lon": lon0 + wxy[:, 0] / (111.32 * np.cos(np.radians(lat0)))}
