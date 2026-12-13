"""Batched GRU backbone, FiLM head and context encoder with manual gradients.

All parameter arrays carry a leading "copy" axis K, so K independent models
(one per sensor, per fog, or a single central model with K=1) are trained in
one vectorised pass. Shapes use these letters:

    K  model copies          B  samples per copy       P  input window length
    du input size            d  hidden size            Q  forecast horizon
    m  context size          dz exogenous feature size hc encoder hidden size

GRU cell (Cho et al. 2014 form):
    z = sig(x Wz + h Uz + bz)
    r = sig(x Wr + h Ur + br)
    n = tanh(x Wn + (r*h) Un + bn)
    h' = (1-z)*n + z*h
FiLM head (Section III, eq. (3)):
    yhat = W[(1 + Ag c) * h + Ab c] + b
Context encoder psi (eq. (2)), output layer initialised at zero:
    c = tanh(V2 tanh(V1 v + c1) + c2)
"""
import numpy as np

SHARED_KEYS = ("Wx", "Uzr", "Un", "bx", "W", "b", "Ag", "Ab")   # theta = (theta^B, theta^H)
BACKBONE_KEYS = ("Wx", "Uzr", "Un", "bx")
HEAD_KEYS = ("W", "b", "Ag", "Ab")
ENC_KEYS = ("V1", "c1", "V2", "c2")


def _sig(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))


def init_shared(rng, du, d, Q, m, K=1, dtype=np.float64):
    """Initialise theta for K copies that start equal (all clients start at theta^0)."""
    s_in, s_h = 1.0 / np.sqrt(du), 1.0 / np.sqrt(d)
    one = {
        "Wx": rng.uniform(-s_in, s_in, (du, 3 * d)),
        "Uzr": rng.uniform(-s_h, s_h, (d, 2 * d)),
        "Un": rng.uniform(-s_h, s_h, (d, d)),
        "bx": np.zeros(3 * d),
        "W": rng.uniform(-s_h, s_h, (Q, d)),
        "b": np.zeros(Q),
        "Ag": rng.normal(0.0, 0.1 / np.sqrt(m), (d, m)),
        "Ab": rng.normal(0.0, 0.1 / np.sqrt(m), (d, m)),
    }
    return {k: np.repeat(v[None].astype(dtype), K, axis=0) for k, v in one.items()}


def init_encoder(rng, din, hc, m, K=1, dtype=np.float64):
    """Context encoder; V2 and c2 start at zero so that c = 0 before fog training."""
    one = {
        "V1": rng.normal(0.0, 1.0 / np.sqrt(din), (din, hc)),
        "c1": np.zeros(hc),
        "V2": np.zeros((hc, m)),
        "c2": np.zeros(m),
    }
    return {k: np.repeat(v[None].astype(dtype), K, axis=0) for k, v in one.items()}


def n_params(p, keys):
    return int(sum(np.prod(p[k].shape[1:]) for k in keys))


# ---------------------------------------------------------------- backbone
def gru_forward(p, X):
    """X: [K,B,P,du] -> last hidden [K,B,d] and the cache for backprop.

    Work arrays are time-major ([K,P,B,...]) so that each step reads contiguous memory,
    and the input projection of all P steps is one matrix product.
    """
    K, B, P, du = X.shape
    d = p["Un"].shape[-1]
    Xt = np.ascontiguousarray(np.swapaxes(X, 1, 2)).reshape(K, P * B, du)
    AX = (np.matmul(Xt, p["Wx"]) + p["bx"][:, None, :]).reshape(K, P, B, 3 * d)
    h = np.zeros((K, B, d), dtype=AX.dtype)
    Hs = np.empty((K, P, B, d), AX.dtype); Zs = np.empty_like(Hs); Rs = np.empty_like(Hs)
    RHs = np.empty_like(Hs); Ns = np.empty_like(Hs)
    Uzr, Un = p["Uzr"], p["Un"]
    for s in range(P):
        azr = AX[:, s, :, : 2 * d] + np.matmul(h, Uzr)
        z = _sig(azr[..., :d])
        r = _sig(azr[..., d:])
        rh = r * h
        n = np.tanh(AX[:, s, :, 2 * d:] + np.matmul(rh, Un))
        Hs[:, s] = h; Zs[:, s] = z; Rs[:, s] = r; RHs[:, s] = rh; Ns[:, s] = n
        h = (1.0 - z) * n + z * h
    return h, (Xt, Hs, Zs, Rs, RHs, Ns)


def gru_backward(p, cache, dh):
    """Backprop through time. Weight gradients are formed once from the stacked steps."""
    Xt, Hs, Zs, Rs, RHs, Ns = cache
    K, P, B, d = Hs.shape
    du = Xt.shape[-1]
    UzrT = np.swapaxes(p["Uzr"], 1, 2)
    UnT = np.swapaxes(p["Un"], 1, 2)
    dAX = np.empty((K, P, B, 3 * d), dtype=dh.dtype)
    for s in reversed(range(P)):
        h, z, r, n = Hs[:, s], Zs[:, s], Rs[:, s], Ns[:, s]
        dan = dh * (1.0 - z) * (1.0 - n * n)
        drh = np.matmul(dan, UnT)
        daz = dh * (h - n) * z * (1.0 - z)
        dar = drh * h * r * (1.0 - r)
        dAX[:, s, :, :d] = daz; dAX[:, s, :, d:2 * d] = dar; dAX[:, s, :, 2 * d:] = dan
        dh = dh * z + drh * r + np.matmul(dAX[:, s, :, : 2 * d], UzrT)
    dA = dAX.reshape(K, P * B, 3 * d)
    g = {"Wx": np.matmul(np.swapaxes(Xt, 1, 2), dA),
         "bx": dA.sum(axis=1),
         "Uzr": np.matmul(np.swapaxes(Hs.reshape(K, P * B, d), 1, 2), dA[..., : 2 * d]),
         "Un": np.matmul(np.swapaxes(RHs.reshape(K, P * B, d), 1, 2), dA[..., 2 * d:])}
    return g


# ---------------------------------------------------------------- head
def head_forward(p, h, c):
    """h: [K,B,d], c: [K,B,m] or None (zero context). Returns yhat [K,B,Q] and cache."""
    if c is None:
        gam = np.ones_like(h)
        bet = np.zeros_like(h)
    else:
        gam = 1.0 + np.matmul(c, np.swapaxes(p["Ag"], 1, 2))
        bet = np.matmul(c, np.swapaxes(p["Ab"], 1, 2))
    u = gam * h + bet
    yhat = np.matmul(u, np.swapaxes(p["W"], 1, 2)) + p["b"][:, None, :]
    return yhat, (h, c, gam, u)


def head_backward(p, cache, dy):
    h, c, gam, u = cache
    g = {"W": np.matmul(np.swapaxes(dy, 1, 2), u), "b": dy.sum(axis=1)}
    du = np.matmul(dy, p["W"])
    dh = du * gam
    if c is None:
        g["Ag"] = np.zeros_like(p["Ag"])
        g["Ab"] = np.zeros_like(p["Ab"])
        dc = None
    else:
        dgam = du * h
        g["Ag"] = np.matmul(np.swapaxes(dgam, 1, 2), c)
        g["Ab"] = np.matmul(np.swapaxes(du, 1, 2), c)
        dc = np.matmul(dgam, p["Ag"]) + np.matmul(du, p["Ab"])
    return g, dh, dc


# ---------------------------------------------------------------- encoder
def enc_forward(q, v):
    """v: [K,B,din] -> c [K,B,m] in [-1,1]^m."""
    a1 = np.matmul(v, q["V1"]) + q["c1"][:, None, :]
    h1 = np.tanh(a1)
    c = np.tanh(np.matmul(h1, q["V2"]) + q["c2"][:, None, :])
    return c, (v, h1, c)


def enc_backward(q, cache, dc):
    v, h1, c = cache
    da2 = dc * (1.0 - c * c)
    g = {"V2": np.matmul(np.swapaxes(h1, 1, 2), da2), "c2": da2.sum(axis=1)}
    dh1 = np.matmul(da2, np.swapaxes(q["V2"], 1, 2))
    da1 = dh1 * (1.0 - h1 * h1)
    g["V1"] = np.matmul(np.swapaxes(v, 1, 2), da1)
    g["c1"] = da1.sum(axis=1)
    return g


# ---------------------------------------------------------------- loss
def loss_and_grads(p, X, Y, c=None, want_dc=False):
    """Mean squared error per copy (mean over B and Q) and its gradients.

    Returns loss [K], grads over SHARED_KEYS, and dL/dc [K,B,m] when want_dc.
    """
    h, gcache = gru_forward(p, X)
    yhat, hcache = head_forward(p, h, c)
    K, B, Q = yhat.shape
    err = yhat - Y
    loss = (err ** 2).mean(axis=(1, 2))
    dy = (2.0 / (B * Q)) * err
    g, dh, dc = head_backward(p, hcache, dy)
    g.update(gru_backward(p, gcache, dh))
    return loss, g, (dc if want_dc else None)


def predict(p, X, c=None):
    h, _ = gru_forward(p, X)
    yhat, _ = head_forward(p, h, c)
    return yhat


def clip_(g, keys, max_norm):
    """Clip each copy's gradient (over `keys`) to Euclidean norm max_norm, in place."""
    if max_norm is None or max_norm <= 0:
        return np.zeros(next(iter(g.values())).shape[0])
    sq = sum((g[k].reshape(g[k].shape[0], -1) ** 2).sum(axis=1) for k in keys)
    norm = np.sqrt(sq)
    scale = np.minimum(1.0, max_norm / np.maximum(norm, 1e-12))
    for k in keys:
        g[k] *= scale.reshape((-1,) + (1,) * (g[k].ndim - 1))
    return norm
