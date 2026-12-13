"""Phase 4 diagnostics on synthetic data: learning-rate and context-mechanism checks (not paper results)."""
import os, sys, json, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from ecdhfl import data as D, fl
from synthetic_sanity import SYN, TRAIN

_REG = {}


def region(spe=15, n_fogs=3, syn=None):
    key = (spe, n_fogs, json.dumps(syn or {}, sort_keys=True))
    if key not in _REG:
        _REG[key] = D.Region(D.make_synthetic(**{**SYN, **(syn or {})}), sensors_per_edge=spe, n_fogs=n_fogs, P=12, Q=12)
    return _REG[key]


def job(args):
    name, meth, seed, over, spe, syn = args
    R = region(spe, 3, syn)
    cfg = fl.Config(method=meth, seed=seed, **{**TRAIN, **over})
    t0 = time.time()
    tr = fl.Trainer(R, cfg, log=lambda *a: None).run()
    ev = tr.evaluate("test")
    c = None
    if tr.ctx_on:
        t = R.origins("test", 6)[:200]
        cc = tr.contexts(np.repeat(t[None], R.E, 0))
        c = float(np.abs(cc).mean())
    return dict(name=name, method=meth, seed=seed, spe=spe, val=[round(h["val_mae"], 3) for h in tr.history],
                test_mae=ev["mae_all"], test_inc=ev["mae_incident"], ctx_abs=c,
                Ag=float(np.abs(tr.theta["Ag"][0]).mean()), Ab=float(np.abs(tr.theta["Ab"][0]).mean()),
                fog_steps=int(tr.fog_used.sum()), wall=round(time.time() - t0, 1))
