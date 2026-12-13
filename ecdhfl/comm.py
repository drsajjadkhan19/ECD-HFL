"""Communication payload and round latency (Proposition 1) and the 6G link model (Section III-C)."""
import numpy as np


def payload_bits(method, D, N, E, F, tau, k_fog, k_cloud, B, m, b=32):
    """Bits per cloud round by link class, following Proposition 1.

    Methods: ecdhfl, ecd_noft (context down and context gradients up), proxyctx (context down),
    hfl, fogft (no context traffic), fedavg
    (sensors exchange models with the cloud every tau steps through their access point),
    local (no traffic). For fedavg one "cloud round" is k_fog*k_cloud FedAvg rounds so that
    every method is compared over the same H = tau*k_fog*k_cloud steps.
    """
    H = tau * k_fog * k_cloud
    out = dict(ul=0.0, dl=0.0, bh=0.0, core=0.0, ctx_dl=0.0, ctx_bh=0.0, ctx_ul=0.0)
    if method == "local":
        return out
    rounds_edge = k_fog * k_cloud
    if method == "fedavg":
        out["ul"] = rounds_edge * N * D * b
        out["bh"] = rounds_edge * (N + E) * D * b          # uploads relayed up, one copy down per edge
        out["core"] = rounds_edge * (N + E) * D * b
        out["dl"] = rounds_edge * E * D * b
        return out
    out["ul"] = rounds_edge * N * D * b
    out["dl"] = rounds_edge * E * D * b
    out["bh"] = k_cloud * 2 * E * D * b
    out["core"] = 2 * F * D * b
    if method in ("ecdhfl", "ecd_noft", "proxyctx"):
        out["ctx_dl"] = H * E * B * m * b             # access-point multicast of contexts
        out["ctx_bh"] = H * E * B * m * b             # fog to edge
    if method in ("ecdhfl", "ecd_noft"):
        out["ctx_ul"] = H * N * B * m * b             # sensors return dL/dc (secure aggregation at the edge)
        out["ctx_bh"] += H * E * B * m * b            # edge sums to the fog
    return out


def total(bits):
    return float(sum(bits.values()))


def uplink_rate(W, n_share, P_tx, dist_m, rho0_db=-30.0, alpha=3.5, N0_dbm_hz=-174.0):
    """Eq. (6): OFDMA share of W among n_share users. Returns bit/s."""
    N0 = 10 ** ((N0_dbm_hz - 30) / 10)
    rho0 = 10 ** (rho0_db / 10)
    snr = n_share * P_tx * rho0 * np.asarray(dist_m, float) ** (-alpha) / (N0 * W)
    return (W / n_share) * np.log2(1.0 + snr)


def multicast_rate(W, P_tx, max_dist_m, **kw):
    return uplink_rate(W, 1, P_tx, max_dist_m, **kw)


def round_latency(D, tau, k_fog, k_cloud, B, m, tau_fog, R_ul_min, R_dl_min, R_bh, R_core,
                  delta_s, delta_f, b=32, context=True, ctx_grad=True, delta_psi=0.0):
    """Upper bound on the duration of one cloud round (seconds), Proposition 1.

    With the context downlink, each sensor step waits for its contexts (fog to edge, then multicast);
    with context gradients, each step also returns B*m values (sensor uplink, then edge to fog).
    """
    ctx = B * m if context else 0
    grad = B * m if (context and ctx_grad) else 0
    step = delta_s + (delta_psi if context else 0.0) + ctx * b / R_bh + ctx * b / R_dl_min + grad * b / R_ul_min + grad * b / R_bh
    edge = tau * step + D * b / R_ul_min + D * b / R_dl_min
    fog = 2 * D * b / R_bh + tau_fog * delta_f
    return k_cloud * (k_fog * edge + fog) + 2 * D * b / R_core
