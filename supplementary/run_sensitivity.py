"""Hyperparameter sensitivity (rolling origin, 29 targets, 5 seeds) and recursive 12-step experiment."""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from csvb_lib import *

_, Y = load_monthly()
N = len(Y)
SEEDS = [42, 43, 44, 45, 46]
CONFIGS = {
    "default (L=12,J=4,H=16,lambda=val)": {},
    "SSA L=6": {"ssa_L": 6},
    "SSA L=9": {"ssa_L": 9},
    "SSA L=18": {"ssa_L": 18},
    "SSA r=1 (trend only)": {"ssa_r": 1},
    "SSA r=5": {"ssa_r": 5},
    "J=2": {"latent": 2},
    "J=8": {"latent": 8},
    "H=8": {"hidden": 8},
    "H=32": {"hidden": 32},
    "beta=0.1": {"beta": 0.1},
    "W=12": {"window": 12},
    "lambda fixed 0.6 (submitted value)": {"lam": 0.6},
}


def job(a):
    name, seed, i = a
    m = CSVB(CONFIGS[name], seed=seed).fit(Y[:i])
    return {"config": name, "seed": seed, "i": i, "yhat": m.predict_next(Y[:i]), "lam": m.lam}


def recursive():
    rows = []
    H = 12
    for seed in SEEDS:
        m = CSVB(seed=seed).fit(Y[:36])
        for lam_mode in ("selected", 0.0):
            hist = list(Y[:36])
            for h in range(H):
                if lam_mode == "selected":
                    p = m.predict_next(np.array(hist))
                else:
                    p = m.predict_parts_lam(np.array(hist), 0.0)
                rows.append({"model": f"CSVB recursive (SSA re-applied, lambda={lam_mode})", "seed": seed,
                             "h": h + 1, "yhat": p})
                hist.append(p)            # SSA is recomputed on the augmented history at the next step
    # SSA-R multi-step recurrent forecast from origin 36
    sc = MinMax().fit(Y[:36])
    hist = list(sc.t(Y[:36]))
    for h in range(H):
        p = ssa_rforecast(np.array(hist), 12, 3)
        rows.append({"model": "SSA-R recursive", "seed": 0, "h": h + 1, "yhat": float(sc.inv(p))})
        hist.append(p)
    for h in range(H):
        rows.append({"model": "Naive (flat)", "seed": 0, "h": h + 1, "yhat": Y[35]})
        rows.append({"model": "SeasonalNaive", "seed": 0, "h": h + 1, "yhat": Y[24 + h]})
    d = pd.DataFrame(rows).groupby(["model", "h"], as_index=False).yhat.mean()
    d["actual"] = [Y[35 + h] for h in d.h]
    d.to_csv("results/recursive.csv", index=False)
    s = d.groupby("model").apply(lambda g: pd.Series({
        "RMSE": np.sqrt(np.mean((g.actual - g.yhat) ** 2)), "MAE": np.mean(np.abs(g.actual - g.yhat))}))
    print(s.round(1))
    s.to_csv("results/recursive_summary.csv")


if __name__ == "__main__":
    if sys.argv[1] == "sens":
        with Pool(2) as p:
            rows = p.map(job, [(c, s, i) for c in CONFIGS for s in SEEDS for i in range(24, N)])
        d = pd.DataFrame(rows)
        d.to_csv("results/sensitivity_raw.csv", index=False)
        e = d.groupby(["config", "i"], as_index=False).yhat.mean()
        out = []
        for c, g in e.groupby("config"):
            g = g.set_index("i")
            for nm, idx in {"R29": range(24, N), "T12": range(36, 48)}.items():
                idx = list(idx)
                out.append({"config": c, "set": nm,
                            "RMSE": float(np.sqrt(np.mean((Y[idx] - g.loc[idx, "yhat"]) ** 2)))})
        o = pd.DataFrame(out).pivot(index="config", columns="set", values="RMSE")
        o["RMSE_R29_naive"] = float(np.sqrt(np.mean((Y[24:] - Y[23:-1]) ** 2)))
        print(o.round(1))
        o.to_csv("results/sensitivity.csv")
    else:
        recursive()
