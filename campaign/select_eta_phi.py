import json, os, shutil, glob
c = json.load(open("configs/main.json"))
cand = {0.1: "runs/orange/ecd_noft_seed0.json", 1.0: "runs_tune/orange/ecd_noft_phi1_seed0.json", 5.0: "runs_tune/orange/ecd_noft_phi5_seed0.json"}
val = {k: json.load(open(p))["history"][-1]["val_mae"] for k, p in cand.items() if os.path.exists(p)}
best = min(val, key=val.get)
print("validation MAE by eta_phi", val, "-> chosen", best)
if best != c["train"].get("eta_phi", 0.1):
    c["train"]["eta_phi"] = best; json.dump(c, open("configs/main.json", "w"))
    os.makedirs("runs_superseded", exist_ok=True)
    for f in glob.glob("runs/*/ecd_noft_*.json") + glob.glob("runs/*/ecdhfl_*.json") + glob.glob("runs/*/proxyctx_*.json"):
        d = f.replace("runs/", "runs_superseded/"); os.makedirs(os.path.dirname(d), exist_ok=True); shutil.move(f, d); print("superseded", f)
json.dump(dict(val=val, chosen=best), open("eta_phi_selection.json", "w"))
