
"""Builds Tables XIV and XV and the numbers quoted in Section VI-K from ./results_additional."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csvb_exp as X
F = X.F
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_additional"
labels, Y, D = X.load_plant(); Wd = X.workdays()
rmse = lambda a, f: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(f)) ** 2)))
WIN = {"29 origins": np.arange(24, 53), "2025": np.arange(36, 48), "Jan–May 2026": np.arange(48, 53), "Jun–Nov 2026": np.arange(53, 59)}
ORI = np.arange(24, 59)

# ---------- Exp 1: forecasts on three scales ----------
P = {}
for sc in ("total", "daily", "workday"):
    st = pd.read_csv(f"{OUT}/main_stats_{sc}.csv"); cs = pd.read_csv(f"{OUT}/main_csvb_{sc}.csv")
    p = st.pivot(index="i", columns="model", values="yhat"); p["CSVB"] = cs.groupby("i").yhat.mean(); P[sc] = p
    if sc == "total": CS = cs
print("CSVB 29 origins (Table III: 8,370):", round(rmse(Y[24:53], P["total"].loc[24:52, "CSVB"])))
print("SD of month-to-month change, kWh / per-day x30.4 / per-weekday x21.7:",
      round(np.std(np.diff(Y[:53]))), round(np.std(np.diff((Y / D)[:53])) * 30.4), round(np.std(np.diff((Y / Wd)[:53])) * 21.7))

# ---------- Exp 2: CSVB-E and three-expert weighting ----------
ets = P["total"]["ETS"]
grid3 = np.round(np.array([(a, b, 1 - a - b) for a in np.arange(0, 1.0001, 0.05) for b in np.arange(0, 1.0001, 0.05) if a + b <= 1.0001]), 2)
eq = np.full(3, 1 / 3); ALPHAS = [0.0, 0.1, 0.3, 1.0, 3.0]
def pick(V, y, a):
    mse = ((V @ grid3.T - y[:, None]) ** 2).mean(0); m0 = ((V @ eq - y) ** 2).mean()
    return grid3[np.argmin(mse / m0 + a * ((grid3 - eq) ** 2).sum(1))]
recs = []
for s, g in CS.groupby("seed"):
    g = g.set_index("i")
    for i in ORI:
        vi = np.arange(i - 6, i); cv = Y[vi] + g.loc[i, [f"vr{k}" for k in range(6)]].to_numpy(float)
        V = np.column_stack([cv, ets.loc[vi].to_numpy(), Y[vi - 1]]); now = np.array([g.loc[i, "yhat"], ets.loc[i], Y[i - 1]])
        wE = np.round(np.arange(0, 1.0001, 0.1), 1); w = wE[int(np.argmin([np.mean((u * cv + (1 - u) * V[:, 1] - Y[vi]) ** 2) for u in wE]))]
        r = {"i": i, "CSVB-E (paper)": w * now[0] + (1 - w) * now[1], "Equal weights (CSVB, ETS, Naive)": float(eq @ now)}
        for a in ALPHAS: r[f"inner α={a}"] = float(pick(V, Y[vi], a) @ now)
        recs.append(r)
M = pd.DataFrame(recs).groupby("i").mean()
M["CSVB"] = P["total"].loc[ORI, "CSVB"]; M["ETS"] = ets.loc[ORI]; M["Naive"] = P["total"].loc[ORI, "Naive"]
fc3 = M[["CSVB", "ETS", "Naive"]]
for a in ALPHAS:
    M[f"past α={a}"] = [float(pick(fc3.loc[[j for j in ORI if i - 12 <= j < i]].to_numpy(), Y[[j for j in ORI if i - 12 <= j < i]], a) @ fc3.loc[i].to_numpy())
                        if sum(1 for j in ORI if i - 12 <= j < i) >= 6 else M.loc[i, "inner α=1.0"] for i in ORI]
for fam in ("inner", "past"):
    out = []
    for i in ORI:
        prior = [j for j in ORI if j < i]
        best = min(ALPHAS, key=lambda a: rmse(Y[prior], M.loc[prior, f"{fam} α={a}"])) if len(prior) >= 6 else 1.0
        out.append(M.loc[i, f"{fam} α={best}"])
    M[f"{fam}, nested α"] = out

# ---------- Exp 4: variational grid ----------
g = pd.read_csv(f"{OUT}/grid_csvb.csv").rename(columns={"tag": "cfg"}); cf = pd.read_csv(f"{OUT}/grid_cfgs.csv").set_index("cfg")
Pm = g.groupby(["cfg", "i"]).yhat.mean().unstack(0)
S4 = cf.join(g.groupby("cfg")[["kl", "active", "lam"]].mean())
S4["RMSE29"] = [rmse(Y[24:53], Pm.loc[24:52, c]) for c in S4.index]; S4["RMSE35"] = [rmse(Y[24:59], Pm.loc[24:58, c]) for c in S4.index]
dflt = S4[(S4.beta == 0.01) & (S4.latent == 4) & (S4.hidden == 16) & (S4.warmup == "linear") & S4.variational].index[0]
det416 = S4[(~S4.variational) & (S4.latent == 4) & (S4.hidden == 16)].index[0]
nest = pd.Series([Pm.loc[i, min(S4.index, key=lambda c: rmse(Y[24:i], Pm.loc[24:i - 1, c]))] if i - 24 >= 6 else Pm.loc[i, dflt] for i in ORI], index=ORI)
print("VAE grid RMSE29 range", round(S4.RMSE29.min()), round(S4.RMSE29.max()), "default", round(S4.loc[dflt, "RMSE29"]), "nested", round(rmse(Y[24:53], nest.loc[24:52])))
print(S4[S4.variational].groupby("beta")[["RMSE29", "kl", "active"]].mean().round(3))
S4.to_csv("exp4_vae_grid_54_configs.csv")

# ---------- Table XIV ----------
ii = WIN["29 origins"]
def vs(f):
    d = F.dm_test(Y[ii], np.asarray(f.loc[ii]), P["total"].loc[ii, "CSVB"].values)
    b = F.bootstrap_rmse_ratio(Y[ii], np.asarray(f.loc[ii]), P["total"].loc[ii, "CSVB"].values, B=5000, block=3, seed=1)
    return f"{b['ratio']:.2f} [{b['ratio_lo']:.2f}, {b['ratio_hi']:.2f}]", f"{d['p_hln']:.2f}"
rows = [("CSVB, monthly totals (Table III)", P["total"]["CSVB"]), ("CSVB per calendar day", P["daily"]["CSVB"]),
        ("CSVB per weekday", P["workday"]["CSVB"]), ("CSVB-E (Section VI-J)", M["CSVB-E (paper)"]),
        ("Three experts, past errors, nested α", M["past, nested α"]), ("Three experts, inner window, nested α", M["inner, nested α"]),
        ("Equal weights (CSVB, ETS, Naive)", M["Equal weights (CSVB, ETS, Naive)"]),
        ("CSVB, VAE grid, nested selection†", nest), ("CSVB, deterministic encoder†", Pm[det416]),
        ("ETS", P["total"]["ETS"]), ("Naive", P["total"]["Naive"])]
T14 = pd.DataFrame([[nm] + [f"{rmse(Y[ix], f.loc[ix]):,.0f}" for ix in WIN.values()] + (["—", "—"] if k == 0 else list(vs(f)))
                    for k, (nm, f) in enumerate(rows)], columns=["Method"] + list(WIN) + ["Ratio [95% CI]", "p"])
print(T14.to_string(index=False)); T14.to_csv("table_XIV_additional_forecasting.csv", index=False)
# calendar normalisation of every method (text of item 1)
for sc in ("daily", "workday"):
    worse = sum(rmse(Y[ii], P[sc].loc[ii, m]) > rmse(Y[ii], P["total"].loc[ii, m]) for m in P["total"].columns if m in P[sc].columns and m != "SSA path only (λ=1)")
    print(sc, "methods worse than on monthly totals:", worse)

# ---------- Table XV ----------
def t15(kind):
    R = pd.read_csv(f"{OUT}/exp5_{kind}_auc.csv").groupby(["rule", "mag"])[["auc", "ap"]].mean()
    Cl = pd.read_csv(f"{OUT}/exp5_{kind}_clean.csv").set_index(["rule", "threshold"])["flags"]
    return R, Cl
spec = [("CSVB residual, development percentile", "CSVB residual (static percentile, paper)", ["dev q=0.90", "dev q=0.95"]),
        ("CSVB residual, adaptive MAD", "CSVB residual, adaptive MAD", ["A > 2.5", "A > 3.0", "A > 3.5"]),
        ("SSA-R residual", "SSA-R residual", None), ("SSA-R residual, adaptive MAD", "SSA-R residual, adaptive MAD", ["A > 2.5", "A > 3.0", "A > 3.5"]),
        ("Naive residual", "Naive residual", None), ("Naive residual, adaptive MAD", "Naive residual, adaptive MAD", ["A > 2.5", "A > 3.0", "A > 3.5"]),
        ("Six-signal fusion (weights in (9))", "Six-signal fusion (paper weights)", ["dev q=0.90", "dev q=0.95"])]
(Ra, Ca), (Rb, Cb) = t15("plant"), t15("ashrae")
fl = lambda cl, r, ths: "/".join(str(int(cl.loc[(r, t)])) for t in ths) if ths else "—"
T15 = pd.DataFrame([[lab, f"{Ra.loc[(r, 3.0)].auc:.3f}", f"{Ra.loc[(r, 3.0)].ap:.3f}", fl(Ca, r, ths),
                     f"{Rb.loc[(r, 3.0)].auc:.3f}", f"{Rb.loc[(r, 3.0)].ap:.3f}", fl(Cb, r, ths)] for lab, r, ths in spec],
                   columns=["Score", "Plant ROC-AUC", "Plant PR-AUC", "Plant flags, no injection (of 17)", "B676 ROC-AUC", "B676 PR-AUC", "B676 flags, no injection (of 56)"])
print(T15.to_string(index=False)); T15.to_csv("table_XV_adaptive_screening.csv", index=False)
