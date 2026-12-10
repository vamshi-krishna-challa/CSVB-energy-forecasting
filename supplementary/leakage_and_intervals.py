"""(1) Leakage audit: perturb all future observations and confirm forecasts are bit-identical.
(2) Empirical split-conformal-style 80%/90% intervals from past rolling-origin errors."""
import json, numpy as np, pandas as pd
from csvb_lib import *
_, Y = load_monthly()
rng = np.random.default_rng(7)
audit = []
for i in (24, 36, 45, 52):
    Yp = Y.copy(); Yp[i:] = Yp[i:] * rng.uniform(0.5, 1.5, len(Yp) - i)
    a = CSVB(seed=42).fit(Y[:i]).predict_next(Y[:i])
    b = CSVB(seed=42).fit(Yp[:i]).predict_next(Yp[:i])
    audit.append({"origin": i, "forecast": a, "forecast_future_perturbed": b, "identical": bool(a == b)})
P = pd.read_csv("results/forecasts_rolling_ensemble.csv", index_col=0)
out = {"leakage_audit": audit}
for m in ("CSVB", "Naive"):
    e = Y[P.index] - P[m].values
    cov = {0.8: [], 0.9: []}; width = {0.8: [], 0.9: []}
    for k in range(8, len(e)):          # need >= 8 past errors
        past = np.abs(e[:k])
        for a in (0.8, 0.9):
            q = np.quantile(past, a, method="higher")
            cov[a].append(abs(e[k]) <= q); width[a].append(2 * q)
    out[m] = {f"cov{int(a*100)}": float(np.mean(cov[a])) for a in cov} | \
             {f"width{int(a*100)}_kwh": float(np.mean(width[a])) for a in width} | {"n_eval": len(cov[0.8])}
print(json.dumps(out, indent=1)); json.dump(out, open("results/leak_intervals.json", "w"), indent=1)
