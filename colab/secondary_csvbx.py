import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import CSVB_revision_colab as F

# expert path: "T" = Theta, "E" = ETS (the frozen variant from the LEAD development step)
EXP = sys.argv[1] if len(sys.argv) > 1 else "E"
NAME = "CSVB-" + EXP

def job(a):
    kind, seed, EXP = a
    if kind == "monthly":
        Y = pd.read_csv("data1_clean.csv").EnergyUsage.to_numpy(float); cfg = dict(F.DEFAULT_CFG); exp = (lambda h: F.f_theta(h, 12)) if EXP == "T" else F.f_ets
        origins = [(i, [i]) for i in range(24, len(Y))]
    else:
        Y = pd.read_csv("ASHRAE_building676_data1_clean.csv").EnergyUsage.to_numpy(float); cfg = dict(F.DEFAULT_CFG, **F.CSVB_DAILY); exp = (lambda h: F.f_theta(h, 7)) if EXP == "T" else (lambda h: F.f_ets(h, 7))
        origins = [(o, list(range(o, min(o + 7, len(Y))))) for o in range(310, len(Y), 7)]
    V, rows = cfg["val_len"], []
    for o, targets in origins:
        m = F.CSVB(cfg, seed=seed).fit(Y[:o]); vi = np.arange(o - V, o)
        cv = Y[vi] + m.val_resid_raw; ev = np.array([exp(Y[:i]) for i in vi])
        grid = np.round(np.arange(0, 1.01, 0.1), 1)
        w = grid[int(np.argmin([np.mean((g * cv + (1 - g) * ev - Y[vi]) ** 2) for g in grid]))]
        for i in targets:
            rows.append(dict(kind=kind, seed=seed, i=i, w=w, yhat=w * m.predict_next(Y[:i]) + (1 - w) * exp(Y[:i])))
    return rows

if __name__ == "__main__":
    with Pool(2) as p:
        out = p.map(job, [(k, s, EXP) for k in ("monthly", "ashrae") for s in (42, 43, 44, 45, 46)])
    d = pd.DataFrame([r for rs in out for r in rs]); d.to_csv(f"secondary_{NAME}.csv", index=False)
    for kind, P, path in [("monthly", pd.read_csv("outputs/forecasts_per_origin.csv"), "data1_clean.csv"),
                          ("ashrae", pd.read_csv("outputs_ashrae/forecasts_ashrae.csv"), "ASHRAE_building676_data1_clean.csv")]:
        Y = pd.read_csv(path).EnergyUsage.to_numpy(float)
        e = d[d.kind == kind].groupby("i").yhat.mean(); idx = e.index.values
        Pm = P.groupby(["model", "i"]).yhat.mean().unstack(0).loc[idx]
        rm = {k: np.sqrt(np.mean((Y[idx] - Pm[k]) ** 2)) for k in Pm.columns if not k.startswith("SSA path")}
        rm[NAME] = np.sqrt(np.mean((Y[idx] - e.values) ** 2))
        s = pd.Series(rm).sort_values(); print(f"\n== {kind}: RMSE (rank of {NAME} = {list(s.index).index(NAME) + 1} of {len(s)}) ==")
        print(s.round(1).head(8).to_string())
        for c in ["CSVB", "Theta", "Naive", "SARIMA", "ETS"]:
            t = F.dm_test(Y[idx], e.values, Pm[c].values); b = F.bootstrap_rmse_ratio(Y[idx], e.values, Pm[c].values, block=3 if kind == "monthly" else 7)
            print(f"   {NAME} vs {c}: ratio {b['ratio']:.3f} [{b['ratio_lo']:.2f}, {b['ratio_hi']:.2f}] HLN p {t['p_hln']:.3f}")
        if kind == "monthly":
            for nm, ix in [("2025", range(36, 48)), ("2026", range(48, 53))]:
                ix = list(ix); print(f"   {nm}: {NAME} {np.sqrt(np.mean((Y[ix]-e.loc[ix])**2)):.0f}  Naive {np.sqrt(np.mean((Y[ix]-Pm.loc[ix,'Naive'])**2)):.0f}  CSVB {np.sqrt(np.mean((Y[ix]-Pm.loc[ix,'CSVB'])**2)):.0f}")
        print("   mean weight on CSVB:", round(d[d.kind == kind].w.mean(), 2))
