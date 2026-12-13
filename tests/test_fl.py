"""Invariants of the training loop: averaging, Proposition 1 bit count, Variant A, Lemma 1, caps, determinism."""
import os, tempfile, numpy as np, pytest
from ecdhfl import data as D, fl, comm as C, model as M, stats as S


@pytest.fixture(scope="module")
def region():
    d = D.make_synthetic(48, 10, seed=3, inc_per_day=10)
    return D.Region(d, sensors_per_edge=8, n_fogs=2, P=6, Q=6)


def small(method, **kw):
    base = dict(method=method, d=8, m=3, hc=8, B=4, Bf=4, tau=3, k_fog=2, k_cloud=2, R=2,
                tau_fog=4, K_max=10, val_max_origins=20, test_stride=12, seed=1, eta=0.05, eta_f=0.05, eta_phi=0.05)
    base.update(kw)
    return fl.Config(**base)


def test_averaging_preserves_virtual_average(region):
    tr = fl.Trainer(region, small("hfl"), log=lambda *a: None)
    rng = np.random.default_rng(0)
    for k in tr.theta:
        tr.theta[k] = tr.theta[k] + rng.standard_normal(tr.theta[k].shape).astype(tr.theta[k].dtype)
    vbar = {k: (tr.p_i.reshape((-1,) + (1,) * (v.ndim - 1)) * v).sum(0) for k, v in tr.theta.items()}
    tr.edge_average()
    for k in vbar:
        assert np.allclose((tr.p_i.reshape((-1,) + (1,) * (tr.theta[k].ndim - 1)) * tr.theta[k]).sum(0), vbar[k], atol=1e-5)
    for e in range(region.E):   # all sensors of an edge now hold one model
        mem = np.nonzero(region.edge_of == e)[0]
        assert np.allclose(tr.theta["Wx"][mem], tr.theta["Wx"][mem[0]])
    tr.global_average()
    assert np.allclose(tr.theta["Wx"], tr.theta["Wx"][0])


@pytest.mark.parametrize("method", ["ecdhfl", "ecd_noft", "proxyctx", "fogft", "hfl", "fedavg", "local"])
def test_bits_match_proposition_1(region, method):
    cfg = small(method)
    tr = fl.Trainer(region, cfg, log=lambda *a: None).run()
    exp = C.payload_bits(method, tr.D, region.N, region.E, region.F, cfg.tau, cfg.k_fog, cfg.k_cloud, cfg.B, cfg.m, cfg.bits)
    for k in exp:
        assert np.isclose(tr.bits[k], cfg.R * exp[k]), (method, k, tr.bits[k], cfg.R * exp[k])


def test_ecdhfl_with_zero_budget_is_variant_a(region):
    a = fl.Trainer(region, small("ecdhfl", K_max=0, eta_phi=0.0), log=lambda *a: None).run()
    b = fl.Trainer(region, small("hfl"), log=lambda *a: None).run()
    for k in M.SHARED_KEYS:
        assert np.array_equal(a.theta[k], b.theta[k]), k
    assert a.evaluate("test")["mae_all"] == b.evaluate("test")["mae_all"]


def test_lemma1_drift_bound_and_cap(region):
    for mu in (0.0, 1.0):
        tr = fl.Trainer(region, small("ecdhfl", mu=mu, eta_f=0.2, clip_fog=1.0), log=lambda *a: None).run()
        assert all(u <= bd + 1e-6 for (_, _, u, bd) in tr.drift_log)
        assert np.all(tr.fog_used <= tr.cfg.K_max)
        assert any(s > 0 for (_, s, _, _) in tr.drift_log)


def test_no_finetune_variant_keeps_theta_at_fog_and_trains_encoder(region):
    tr = fl.Trainer(region, small("ecd_noft"), log=lambda *a: None).run()
    assert all(u == 0.0 for (_, _, u, _) in tr.drift_log)
    assert np.abs(tr.phi["V2"]).sum() > 0          # encoder trained from the sensors' context gradients
    assert tr.phi_steps == tr.cfg.R * tr.cfg.H()


def test_determinism(region):
    a = fl.Trainer(region, small("ecdhfl"), log=lambda *a: None).run()
    b = fl.Trainer(region, small("ecdhfl"), log=lambda *a: None).run()
    for k in M.SHARED_KEYS:
        assert np.array_equal(a.theta[k], b.theta[k])


def test_npz_roundtrip_and_runner():
    d = D.make_synthetic(24, 6, seed=5)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "r.npz"); D.save_npz(p, d)
        d2 = D.load_npz(p)
        assert np.array_equal(d2["traffic"], d["traffic"])
        import json
        cfg = {"region": {"sensors_per_edge": 6, "n_fogs": 2, "P": 6, "Q": 6},
               "train": {"d": 8, "m": 3, "hc": 8, "B": 4, "Bf": 4, "tau": 2, "k_fog": 1, "k_cloud": 2, "R": 1,
                         "val_max_origins": 10, "test_stride": 24}}
        cp = os.path.join(tmp, "c.json"); json.dump(cfg, open(cp, "w"))
        from ecdhfl import run
        out = run.main(["--data", p, "--config", cp, "--method", "ecdhfl", "--seed", "0", "--out", tmp])
        res = json.load(open(out))
        assert np.isfinite(res["test"]["mae_all"]) and len(res["test"]["sensor_mae"]) == 24
        assert run.main(["--data", p, "--config", cp, "--method", "ecdhfl", "--seed", "0", "--out", tmp]) == out


def test_holm_and_wilcoxon():
    assert np.allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 200); r = S.paired_wilcoxon(a + 0.5, a)
    assert r["p"] < 1e-10 and abs(r["mean_diff"] - 0.5) < 1e-9 and r["ci_low"] <= 0.5 <= r["ci_high"]


def test_e2e_encoder_gradient_matches_finite_difference(region):
    import copy
    cfg = small("ecd_noft", eta=0.0, eta_phi=1e-3, clip_phi=0.0)
    cfg_d = fl.Config(**{**cfg.__dict__, "d": 8})
    tr = fl.Trainer(region, cfg_d, log=lambda *a: None)
    rng = np.random.default_rng(7)
    for k in M.ENC_KEYS:                       # move away from the zero initialisation
        tr.phi[k] = tr.phi[k] + 0.3 * rng.standard_normal(tr.phi[k].shape).astype(tr.phi[k].dtype)
    for k in M.SHARED_KEYS:
        tr.theta[k] = tr.theta[k].astype(np.float64)
    for k in M.ENC_KEYS:
        tr.phi[k] = tr.phi[k].astype(np.float64)
    states = [copy.deepcopy(r.bit_generator.state) for r in tr.edge_rng]
    t_edge = np.stack([r.choice(tr.train_t, cfg.B) for r in tr.edge_rng])
    for r, s in zip(tr.edge_rng, states):
        r.bit_generator.state = s
    phi0 = {k: v.copy() for k, v in tr.phi.items()}
    tr.sensor_step(0)
    g_ana = {k: -(tr.phi[k] - phi0[k]) / cfg.eta_phi for k in M.ENC_KEYS}
    p_if = tr.p_i / np.bincount(region.fog_of, weights=tr.p_i)[region.fog_of]

    def obj(phi, f):
        q = {k: v[region.fog_of_edge] for k, v in phi.items()}
        c_edge, _ = M.enc_forward(q, region.exo_batch(t_edge, np.arange(region.E)))
        X, Y = tr._client_batch(t_edge, np.arange(region.N))
        loss, _, _ = M.loss_and_grads(tr.theta, X.astype(np.float64), Y.astype(np.float64), c_edge[region.edge_of])
        return float((p_if * loss)[region.fog_of == f].sum())

    for f in range(region.F):
        for k in ("V1", "V2", "c2"):
            idx = (f,) + tuple(rng.integers(0, s) for s in phi0[k].shape[1:])
            ph = {kk: vv.copy() for kk, vv in phi0.items()}
            ph[k][idx] += 1e-6; fp = obj(ph, f)
            ph[k][idx] -= 2e-6; fm = obj(ph, f)
            num = (fp - fm) / 2e-6
            assert abs(num - g_ana[k][idx]) <= 1e-4 * (abs(num) + abs(g_ana[k][idx])) + 1e-8, (k, num, g_ana[k][idx])
