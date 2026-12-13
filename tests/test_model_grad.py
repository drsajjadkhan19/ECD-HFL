"""Finite-difference checks of the manual gradients in ecdhfl.model."""
import numpy as np
from ecdhfl import model as M


def _num_grad(f, arr, idx_list, eps=1e-6):
    out = []
    for idx in idx_list:
        old = arr[idx]
        arr[idx] = old + eps; fp = f()
        arr[idx] = old - eps; fm = f()
        arr[idx] = old
        out.append((fp - fm) / (2 * eps))
    return np.array(out)


def test_shared_and_context_gradients():
    rng = np.random.default_rng(0)
    K, B, P, du, d, Q, m = 2, 3, 4, 5, 6, 3, 2
    p = M.init_shared(rng, du, d, Q, m, K)
    for k in p:  # break symmetry between copies and make Ag, Ab non-trivial
        p[k] = p[k] + 0.1 * rng.standard_normal(p[k].shape)
    X = rng.standard_normal((K, B, P, du)); Y = rng.standard_normal((K, B, Q))
    c = np.tanh(rng.standard_normal((K, B, m)))
    loss, g, dc = M.loss_and_grads(p, X, Y, c, want_dc=True)
    f = lambda: M.loss_and_grads(p, X, Y, c)[0].sum()
    worst = 0.0
    for key in M.SHARED_KEYS:
        idxs = [tuple(rng.integers(0, s) for s in p[key].shape) for _ in range(6)]
        num = _num_grad(f, p[key], idxs)
        ana = np.array([g[key][i] for i in idxs])
        rel = np.max(np.abs(num - ana) / (np.abs(num) + np.abs(ana) + 1e-8))
        worst = max(worst, rel)
        assert rel < 1e-5, (key, rel)
    idxs = [tuple(rng.integers(0, s) for s in c.shape) for _ in range(6)]
    num = _num_grad(f, c, idxs); ana = np.array([dc[i] for i in idxs])
    assert np.max(np.abs(num - ana) / (np.abs(num) + np.abs(ana) + 1e-8)) < 1e-5
    print("worst relative error over shared keys", worst)


def test_encoder_gradients():
    rng = np.random.default_rng(1)
    K, B, din, hc, m = 2, 4, 7, 5, 3
    q = M.init_encoder(rng, din, hc, m, K)
    q["V2"] += 0.3 * rng.standard_normal(q["V2"].shape); q["c2"] += 0.1
    v = rng.standard_normal((K, B, din)); w = rng.standard_normal((K, B, m))
    c, cache = M.enc_forward(q, v)
    g = M.enc_backward(q, cache, w)            # gradient of sum(w * c)
    f = lambda: (w * M.enc_forward(q, v)[0]).sum()
    for key in M.ENC_KEYS:
        idxs = [tuple(rng.integers(0, s) for s in q[key].shape) for _ in range(6)]
        num = _num_grad(f, q[key], idxs); ana = np.array([g[key][i] for i in idxs])
        assert np.max(np.abs(num - ana) / (np.abs(num) + np.abs(ana) + 1e-8)) < 1e-5, key


def test_zero_init_encoder_gives_zero_context_and_plain_head():
    rng = np.random.default_rng(2)
    q = M.init_encoder(rng, 6, 4, 3, K=1)
    c, _ = M.enc_forward(q, rng.standard_normal((1, 5, 6)))
    assert np.all(c == 0.0)
    p = M.init_shared(rng, 4, 5, 2, 3, K=1)
    X = rng.standard_normal((1, 5, 3, 4))
    assert np.allclose(M.predict(p, X, c), M.predict(p, X, None))
