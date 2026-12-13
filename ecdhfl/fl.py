"""ECD-HFL training loop (Algorithm 1) and the comparison methods.

methods
    ecdhfl    ECD-HFL: the fog trains its context encoder end to end on the sensor loss, from the
              per-edge sum of dL/dc that the sensors return, and fine-tunes theta on edge means
              with a proximal term under the cumulative cap K_max
    ecd_noft  ECD-HFL without fog fine-tuning of theta
    proxyctx  ablation: the encoder is trained only on the fog's edge-mean proxy loss (the design
              approved in Phase 3 before the Phase 4 checks), with fog fine-tuning of theta
    fogft     trainable fog without context: fog fine-tunes theta on edge means, contexts stay zero
    hfl       Variant A: three-tier HFL, fog only aggregates, contexts stay zero
    fedavg    two-tier FedAvg: global average every tau steps
    local     every sensor trains alone
A centralised reference is fedavg with tau = 1 (one global SGD step per round).
"""
from dataclasses import dataclass, asdict, field
import time
import numpy as np
from . import model as M
from . import comm as C

METHODS = ("ecdhfl", "ecd_noft", "proxyctx", "fogft", "hfl", "fedavg", "local")


@dataclass
class Config:
    method: str = "ecdhfl"
    d: int = 32                 # GRU hidden size
    m: int = 8                  # context size
    hc: int = 32                # encoder hidden size
    B: int = 16                 # intervals per sensor step
    Bf: int = 16                # intervals per edge in a fog step
    tau: int = 10               # sensor steps per edge round
    k_fog: int = 2              # edge rounds per fog round
    k_cloud: int = 2            # fog rounds per cloud round
    R: int = 30                 # cloud rounds
    eta: float = 0.5            # tuned on validation in Phase 5
    eta_f: float = 0.5
    eta_phi: float = 0.1
    mu: float = 1.0
    tau_fog: int = 10
    K_max: int = 400            # cap on fog fine-tuning steps of theta
    K_phi: int = 0              # cap on encoder updates, 0 = no cap
    patience: int = 5           # early-stopping patience in fog steps
    fog_val_per_edge: int = 64
    clip_fog: float = 5.0       # G_L
    clip_phi: float = 0.0       # encoder gradient clipping, 0 = none (the analysis uses plain SGD)
    clip_client: float = 0.0    # 0 disables (the analysis assumes plain SGD)
    seed: int = 0
    val_stride: int = 6
    val_max_origins: int = 400
    test_stride: int = 3
    chunk: int = 256            # sensors per vectorised block
    bits: int = 32

    def H(self):
        return self.tau * self.k_fog * self.k_cloud


def _avg(p, groups, n_groups, w):
    """Weighted mean of each param over the copies of each group, broadcast back."""
    out = {}
    W = np.zeros((n_groups, len(groups)))
    W[groups, np.arange(len(groups))] = w
    W /= W.sum(1, keepdims=True)
    for k, v in p.items():
        flat = v.reshape(v.shape[0], -1)
        mean = W @ flat
        out[k] = mean[groups].reshape(v.shape)
    return out


def _select(p, idx):
    return {k: v[idx] for k, v in p.items()}


class Trainer:
    def __init__(self, region, cfg: Config, log=print):
        assert cfg.method in METHODS, cfg.method
        self.R, self.cfg, self.log = region, cfg, log
        rng = np.random.default_rng(cfg.seed)
        Rg = region
        assert cfg.eta_f * cfg.mu < 1.0, "Lemma 1 needs eta_f * mu < 1"
        self.ctx_on = cfg.method in ("ecdhfl", "ecd_noft", "proxyctx")
        self.e2e = cfg.method in ("ecdhfl", "ecd_noft")
        self.fog_theta = cfg.method in ("ecdhfl", "proxyctx", "fogft")
        self.fog_phi = cfg.method == "proxyctx"
        self.phi_steps = 0
        self.theta = M.init_shared(rng, Rg.du, cfg.d, Rg.Q, cfg.m, K=Rg.N, dtype=Rg.dtype)
        self.D = M.n_params(self.theta, M.SHARED_KEYS)
        self.phi = M.init_encoder(rng, Rg.P * Rg.dz, cfg.hc, cfg.m, K=Rg.F, dtype=Rg.dtype)
        self.edge_rng = [np.random.default_rng([cfg.seed, 1, e]) for e in range(Rg.E)]   # seed shared by edge, its sensors and its fog
        self.fog_rng = [np.random.default_rng([cfg.seed, 2, f]) for f in range(Rg.F)]
        self.train_t = Rg.origins("train")
        vt = Rg.origins("val")
        vr = np.random.default_rng([cfg.seed, 3])
        self.fog_val_t = np.sort(vr.choice(vt, min(cfg.fog_val_per_edge, len(vt)), replace=False))
        self.val_t = vt[:: cfg.val_stride][: cfg.val_max_origins]
        self.fog_used = np.zeros(Rg.F, int)
        self.p_i = Rg.n_i / Rg.n_i.sum()
        self.bits = dict(ul=0.0, dl=0.0, bh=0.0, core=0.0, ctx_dl=0.0, ctx_bh=0.0, ctx_ul=0.0)
        self.history, self.drift_log = [], []

    # ----------------------------------------------------------- contexts
    def contexts(self, t_edge, edges=None):
        """Context per edge for time stamps t_edge [len(edges),B] -> [len(edges),B,m], or None."""
        if not self.ctx_on:
            return None
        Rg = self.R
        edges = np.arange(Rg.E) if edges is None else np.asarray(edges)
        q = _select(self.phi, Rg.fog_of_edge[edges])
        c, _ = M.enc_forward(q, Rg.exo_batch(t_edge, edges))
        return c

    # ----------------------------------------------------------- one sensor step
    def sensor_step(self, j):
        cfg, Rg = self.cfg, self.R
        t_edge = np.stack([r.choice(self.train_t, cfg.B) for r in self.edge_rng])     # [E,B]
        train_phi = self.e2e and (cfg.K_phi <= 0 or self.phi_steps < cfg.K_phi)
        if train_phi:
            q = _select(self.phi, Rg.fog_of_edge)
            c_edge, ecache = M.enc_forward(q, Rg.exo_batch(t_edge, np.arange(Rg.E)))
            dc_edge = np.zeros_like(c_edge)
            p_if = self.p_i / np.bincount(Rg.fog_of, weights=self.p_i)[Rg.fog_of]          # p_{i|f}
        else:
            c_edge = self.contexts(t_edge)
        losses = np.zeros(Rg.N)
        for a in range(0, Rg.N, cfg.chunk):
            idx = np.arange(a, min(a + cfg.chunk, Rg.N))
            X, Y = self._client_batch(t_edge, idx)
            c = None if c_edge is None else c_edge[Rg.edge_of[idx]]
            p = _select(self.theta, idx)
            loss, g, dc = M.loss_and_grads(p, X, Y, c, want_dc=train_phi)
            if train_phi:   # per-edge weighted sum of dL/dc, formed by secure aggregation at the edge
                np.add.at(dc_edge, Rg.edge_of[idx], p_if[idx][:, None, None] * dc)
            if cfg.clip_client > 0:
                M.clip_(g, M.SHARED_KEYS, cfg.clip_client)
            for k in M.SHARED_KEYS:
                self.theta[k][idx] -= cfg.eta * g[k]
            losses[idx] = loss
        if train_phi:
            gq = M.enc_backward(_select(self.phi, Rg.fog_of_edge), ecache, dc_edge)    # per edge
            for f in range(Rg.F):
                es = np.nonzero(Rg.fog_of_edge == f)[0]
                gf = {k: gq[k][es].sum(0, keepdims=True) for k in M.ENC_KEYS}
                M.clip_(gf, M.ENC_KEYS, cfg.clip_phi)
                for k in M.ENC_KEYS:
                    self.phi[k][f] -= cfg.eta_phi * gf[k][0]
            self.phi_steps += 1
            self.bits["ctx_ul"] += Rg.N * cfg.B * cfg.m * cfg.bits
            self.bits["ctx_bh"] += Rg.E * cfg.B * cfg.m * cfg.bits
        return losses

    def _client_batch(self, t_edge, idx):
        Rg = self.R
        t = t_edge[Rg.edge_of[idx]]
        w = t[..., None] + np.arange(-Rg.P + 1, 1)
        ar = idx[:, None, None]
        X = np.concatenate([Rg.x[w, ar, :], Rg.cal[w]], axis=-1)
        ty = t[..., None] + np.arange(1, Rg.Q + 1)
        Y = Rg.x[ty, ar, 2]
        return X, Y

    # ----------------------------------------------------------- fog round
    def fog_loss(self, theta_f, phi_f, edges, t_edge):
        Rg = self.R
        X, Y = Rg.edge_batch(t_edge, edges)
        X = X.reshape(1, -1, Rg.P, Rg.du); Y = Y.reshape(1, -1, Rg.Q)
        c = None
        if self.ctx_on:
            c, _ = M.enc_forward(phi_f, Rg.exo_batch(t_edge, edges).reshape(1, X.shape[1], -1))
        return float(M.loss_and_grads(theta_f, X, Y, c)[0][0])

    def fog_train(self, f, theta_bar):
        """Proximal fog steps (eqs. (7), (8)) with early stopping and the cumulative cap."""
        cfg, Rg = self.cfg, self.R
        edges = np.nonzero(Rg.fog_of_edge == f)[0]
        theta_f = {k: v.copy() for k, v in theta_bar.items()}
        phi_f = _select(self.phi, [f])
        steps, best, since = 0, None, 0
        tv = np.repeat(self.fog_val_t[None], len(edges), 0)
        if (self.fog_theta or self.fog_phi) and self.fog_used[f] < cfg.K_max:
            best = self.fog_loss(theta_f, phi_f, edges, tv)
            while steps < cfg.tau_fog and self.fog_used[f] < cfg.K_max:
                t = self.fog_rng[f].choice(self.train_t, (len(edges), cfg.Bf))
                X, Y = Rg.edge_batch(t, edges)
                X = X.reshape(1, -1, Rg.P, Rg.du); Y = Y.reshape(1, -1, Rg.Q)
                c, ecache = None, None
                if self.ctx_on:
                    c, ecache = M.enc_forward(phi_f, Rg.exo_batch(t, edges).reshape(1, X.shape[1], -1))
                loss, g, dc = M.loss_and_grads(theta_f, X, Y, c, want_dc=self.fog_phi)
                if self.fog_theta:
                    M.clip_(g, M.SHARED_KEYS, cfg.clip_fog)
                    for k in M.SHARED_KEYS:
                        theta_f[k] -= cfg.eta_f * (g[k] + cfg.mu * (theta_f[k] - theta_bar[k]))
                if self.fog_phi:
                    gq = M.enc_backward(phi_f, ecache, dc)
                    M.clip_(gq, M.ENC_KEYS, cfg.clip_phi)
                    for k in M.ENC_KEYS:
                        phi_f[k] -= cfg.eta_phi * gq[k]
                steps += 1; self.fog_used[f] += 1
                vl = self.fog_loss(theta_f, phi_f, edges, tv)
                if vl < best - 1e-9:
                    best, since = vl, 0
                else:
                    since += 1
                    if since >= cfg.patience:
                        break
        for k in M.ENC_KEYS:
            self.phi[k][f] = phi_f[k][0]
        u = np.sqrt(sum(((theta_f[k] - theta_bar[k]) ** 2).sum() for k in M.SHARED_KEYS))
        if cfg.mu > 0:
            bound = cfg.clip_fog / cfg.mu * (1 - (1 - cfg.eta_f * cfg.mu) ** steps)
        else:
            bound = cfg.eta_f * steps * cfg.clip_fog
        self.drift_log.append((f, steps, float(u), float(bound)))
        return theta_f, steps

    # ----------------------------------------------------------- aggregation
    def edge_average(self):
        self.theta = _avg(self.theta, self.R.edge_of, self.R.E, self.p_i)

    def global_average(self):
        self.theta = _avg(self.theta, np.zeros(self.R.N, int), 1, self.p_i)

    def fog_round(self, last_in_cloud_round):
        Rg, cfg = self.R, self.cfg
        b = cfg.bits
        avg = _avg(self.theta, Rg.fog_of, Rg.F, self.p_i)               # theta_bar_f broadcast to sensors
        for f in range(Rg.F):
            members = np.nonzero(Rg.fog_of == f)[0]
            theta_bar = _select(avg, members[:1])
            theta_f, _ = self.fog_train(f, theta_bar)
            for k in M.SHARED_KEYS:
                self.theta[k][members] = theta_f[k][0]
        self.bits["bh"] += Rg.E * self.D * b                               # edge models up to the fog
        if not last_in_cloud_round:
            self.bits["bh"] += Rg.E * self.D * b                           # fog models down to the edges

    def cloud_round(self):
        Rg, b = self.R, self.cfg.bits
        self.global_average()
        self.bits["core"] += 2 * Rg.F * self.D * b
        self.bits["bh"] += Rg.E * self.D * b                               # cloud model down to the edges

    # ----------------------------------------------------------- main loop
    def run(self):
        cfg, Rg = self.cfg, self.R
        H, b = cfg.H(), cfg.bits
        T = cfg.R * H
        t0 = time.time()
        for j in range(T):
            self.sensor_step(j)
            if self.ctx_on:
                self.bits["ctx_bh"] += Rg.E * cfg.B * cfg.m * b
                self.bits["ctx_dl"] += Rg.E * cfg.B * cfg.m * b
            if cfg.method == "local":
                pass
            elif cfg.method == "fedavg":
                if (j + 1) % cfg.tau == 0:
                    self.global_average()
                    self.bits["ul"] += Rg.N * self.D * b
                    self.bits["bh"] += (Rg.N + Rg.E) * self.D * b
                    self.bits["core"] += (Rg.N + Rg.E) * self.D * b
                    self.bits["dl"] += Rg.E * self.D * b
            else:
                if (j + 1) % cfg.tau == 0:
                    self.edge_average()
                    self.bits["ul"] += Rg.N * self.D * b
                    self.bits["dl"] += Rg.E * self.D * b
                if (j + 1) % (cfg.tau * cfg.k_fog) == 0:
                    self.fog_round(last_in_cloud_round=((j + 1) % H == 0))
                if (j + 1) % H == 0:
                    self.cloud_round()
            if (j + 1) % H == 0:
                r = (j + 1) // H
                ev = self.evaluate("val", origins=self.val_t)
                rec = dict(round=r, step=j + 1, val_mae=ev["mae_all"], val_rmse=ev["rmse_all"],
                           bits_total=C.total(self.bits), fog_steps=int(self.fog_used.sum()),
                           wall_s=round(time.time() - t0, 2))
                self.history.append(rec)
                self.log(f"[{cfg.method} seed {cfg.seed}] round {r}/{cfg.R} val MAE {ev['mae_all']:.3f} mph "
                         f"bits {rec['bits_total']:.3e} fog steps {rec['fog_steps']} ({rec['wall_s']} s)")
        return self

    # ----------------------------------------------------------- evaluation
    def evaluate(self, split, origins=None, stride=None, per_sensor=False):
        """Speed errors in mph at horizons 15, 30, 60 min and over all 12 steps."""
        Rg, cfg = self.R, self.cfg
        if origins is None:
            origins = Rg.origins(split, stride or cfg.test_stride)
        hz = np.array([h for h in (3, 6, 12) if h <= Rg.Q]) - 1
        sae = np.zeros((Rg.N, Rg.Q)); sse = np.zeros((Rg.N, Rg.Q)); sape = np.zeros((Rg.N, Rg.Q))
        cnt = np.zeros((Rg.N, Rg.Q)); inc_ae = np.zeros(Rg.N); inc_cnt = np.zeros(Rg.N)
        for a in range(0, len(origins), 64):
            t = origins[a:a + 64]
            t_edge = np.repeat(t[None], Rg.E, 0)
            c_edge = self.contexts(t_edge)
            for s in range(0, Rg.N, cfg.chunk):
                idx = np.arange(s, min(s + cfg.chunk, Rg.N))
                X, Y = self._client_batch(t_edge, idx)
                c = None if c_edge is None else c_edge[Rg.edge_of[idx]]
                yh = M.predict(_select(self.theta, idx), X, c)
                yh_m = Rg.denorm_speed(yh, idx); y_m = Rg.denorm_speed(Y, idx)
                ty = t[None, :, None] + np.arange(1, Rg.Q + 1)[None, None, :]
                valid = ~Rg.missing[ty, idx[:, None, None]]
                err = np.abs(yh_m - y_m) * valid
                sae[idx] += err.sum(1); sse[idx] += ((yh_m - y_m) ** 2 * valid).sum(1)
                sape[idx] += (err / np.maximum(y_m, 5.0)).sum(1); cnt[idx] += valid.sum(1)
                im = Rg.inc_mask[t][:, idx].T                                  # [n,b] incident ahead
                ae_ob = err.sum(2) / np.maximum(valid.sum(2), 1)
                inc_ae[idx] += (ae_ob * im).sum(1); inc_cnt[idx] += im.sum(1)
        tot = np.maximum(cnt.sum(0), 1)
        out = {"mae_all": float(sae.sum() / cnt.sum()), "rmse_all": float(np.sqrt(sse.sum() / cnt.sum())),
               "mape_all": float(100 * sape.sum() / cnt.sum())}
        for h in hz:
            out[f"mae_{(h + 1) * 5}min"] = float(sae[:, h].sum() / tot[h])
            out[f"rmse_{(h + 1) * 5}min"] = float(np.sqrt(sse[:, h].sum() / tot[h]))
            out[f"mape_{(h + 1) * 5}min"] = float(100 * sape[:, h].sum() / tot[h])
        out["mae_incident"] = float(inc_ae.sum() / max(inc_cnt.sum(), 1)); out["n_incident"] = int(inc_cnt.sum())
        if per_sensor:
            out["sensor_mae"] = (sae.sum(1) / np.maximum(cnt.sum(1), 1)).tolist()
            out["sensor_mae_incident"] = np.where(inc_cnt > 0, inc_ae / np.maximum(inc_cnt, 1), np.nan).tolist()
        return out

    def summary(self, test=True):
        cfg = self.cfg
        res = {"config": asdict(cfg), "D": self.D, "N": self.R.N, "E": self.R.E, "F": self.R.F,
               "bits": self.bits, "bits_total": C.total(self.bits), "history": self.history,
               "fog_steps": self.fog_used.tolist(),
               "drift": [dict(fog=f, steps=s, u=u, bound=bd) for f, s, u, bd in self.drift_log]}
        if test:
            res["test"] = self.evaluate("test", per_sensor=True)
        return res
