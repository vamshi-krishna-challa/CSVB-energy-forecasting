"""Tables and statistics for the forecasting experiments."""
import json

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from scipy import stats as st

from csvb_lib import *

R = "results"
months, Y = load_monthly()
N = len(Y)

stat = pd.read_csv(f"{R}/fc_stat.csv")
nn = pd.read_csv(f"{R}/fc_nn.csv")
cs = pd.read_csv(f"{R}/fc_csvb.csv")
fx = pd.read_csv(f"{R}/fc_csvb_fixed.csv")

# derived CSVB arms from the same fitted networks
der = []
for _, r in cs[cs.model == "CSVB"].iterrows():
    der.append({**r, "model": "-TrendBlend (lambda=0)", "yhat": r["nn"]})
    der.append({**r, "model": "SSA path only (lambda=1)", "yhat": r["path"]})
cs_all = pd.concat([cs, pd.DataFrame(der)], ignore_index=True)

seeded = pd.concat([nn, cs_all], ignore_index=True)
ens = seeded.groupby(["model", "i"], as_index=False)["yhat"].mean()   # 5-seed ensemble forecast
allf = pd.concat([stat[["model", "i", "yhat"]], ens], ignore_index=True)
P = allf.pivot(index="i", columns="model", values="yhat")

SETS = {"R29": np.arange(24, N), "T12": np.arange(36, 48), "N5": np.arange(48, N), "R17": np.arange(36, N)}
ORDER = ["CSVB", "SSA path only (lambda=1)", "SSA-R", "Naive", "SeasonalNaive", "ARIMA", "SARIMA", "ETS",
         "Theta", "Ridge-AR", "XGBoost", "LSTM", "BiLSTM", "VAE-LSTM", "Transformer"]
ABL = ["CSVB", "BiLSTM->LSTM", "-VAE", "-TrendBlend (lambda=0)", "-SSA"]


def table(idx, models, scale_hist):
    y = Y[idx]
    rows = []
    for m in models:
        mt = metrics(y, P.loc[idx, m].values, scale_hist)
        rows.append({"model": m, **mt})
    t = pd.DataFrame(rows).set_index("model")
    t["RelRMSE_vs_Naive"] = t["RMSE"] / t.loc["Naive", "RMSE"] if "Naive" in t.index else np.nan
    return t


def tests(idx, ref, comps, B=5000):
    y = Y[idx]
    rows = []
    for c in comps:
        d = dm_test(y, P.loc[idx, ref].values, P.loc[idx, c].values)
        b = bootstrap_rmse_ratio(y, P.loc[idx, ref].values, P.loc[idx, c].values, B=B, block=3, seed=1)
        rows.append({"comparator": c, "dbar": d["dbar"], "DM": d["DM"], "p_DM": d["p_norm"],
                     "HLN": d["HLN"], "p_HLN": d["p_hln"], "dz": d["dz"],
                     "RMSE_ratio": b["ratio"], "ratio_lo": b["ratio_lo"], "ratio_hi": b["ratio_hi"],
                     "n_for_80pct_power": n_for_power(d["dz"]),
                     "power_at_n": achieved_power(d["dz"], len(idx)) if np.isfinite(d["dz"]) else np.nan})
    t = pd.DataFrame(rows).set_index("comparator")
    t["p_HLN_Holm"] = holm(t["p_HLN"].values)
    return t


out = {}
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
for name, idx in SETS.items():
    scale_hist = Y[: idx[0]]
    tb = table(idx, ORDER, scale_hist)
    ab = table(idx, ABL + ["Naive"], scale_hist)
    ts = tests(idx, "CSVB", [m for m in ORDER if m != "CSVB"])
    tsa = tests(idx, "CSVB", [m for m in ABL if m != "CSVB"])
    ts_ssa = tests(idx, "SSA path only (lambda=1)", ["Naive", "SeasonalNaive", "ARIMA", "ETS"])
    tb.to_csv(f"{R}/table_{name}.csv"); ab.to_csv(f"{R}/ablation_{name}.csv")
    ts.to_csv(f"{R}/tests_{name}.csv"); tsa.to_csv(f"{R}/tests_ablation_{name}.csv")
    ts_ssa.to_csv(f"{R}/tests_ssaonly_{name}.csv")
    print(f"\n==== {name}: targets {months[idx[0]]}..{months[idx[-1]]} (n={len(idx)}) ====")
    print(tb.round(3).to_string())
    print(ts.round(4).to_string())
    print("-- ablation"); print(ab.round(3).to_string()); print(tsa.round(4).to_string())
    print("-- SSA-only vs simple"); print(ts_ssa.round(4).to_string())

# per-seed variability (rolling R29 and T12)
for name in ("R29", "T12"):
    idx = SETS[name]
    rows = []
    for (m, s), g in seeded[seeded.i.isin(idx)].groupby(["model", "seed"]):
        g = g.set_index("i").loc[idx]
        rows.append({"model": m, "seed": s, "RMSE": float(np.sqrt(np.mean((Y[idx] - g.yhat) ** 2)))})
    sd = pd.DataFrame(rows).groupby("model").RMSE.agg(["mean", "std", "min", "max"])
    sd.to_csv(f"{R}/seed_rmse_{name}.csv")
    print(f"\n-- per-seed RMSE {name}"); print(sd.round(1).to_string())
    # count seeds where ablation beats full
    piv = pd.DataFrame(rows).pivot(index="seed", columns="model", values="RMSE")
    for a in ["BiLSTM->LSTM", "-VAE", "-TrendBlend (lambda=0)", "-SSA"]:
        print(f"   seeds where {a} has lower RMSE than CSVB: {(piv[a] < piv['CSVB']).sum()}/5")

# lambda stability across origins
lam = cs[cs.model == "CSVB"].groupby("i").lam.agg(list)
lam_flat = cs[cs.model == "CSVB"].lam
out["lambda_counts"] = lam_flat.value_counts().sort_index().to_dict()
out["lambda_mean"] = float(lam_flat.mean())
out["lambda_per_origin_mean"] = cs[cs.model == "CSVB"].groupby("i").lam.mean().round(2).to_dict()
print("\nlambda counts over 29 origins x 5 seeds:", out["lambda_counts"], "mean", out["lambda_mean"])

# fixed-origin protocol (original Table I protocol) for CSVB variants
fxe = fx.groupby(["model", "i"], as_index=False)["yhat"].mean().pivot(index="i", columns="model", values="yhat")
idx = SETS["T12"]
fx_rows = []
for m in fxe.columns:
    fx_rows.append({"model": m, **metrics(Y[idx], fxe.loc[idx, m].values, Y[:36])})
fxs = fx.groupby(["model", "seed"]).apply(lambda g: np.sqrt(np.mean((Y[g.set_index('i').loc[idx].index] - g.set_index('i').loc[idx].yhat) ** 2)))
print("\nfixed-origin T12 (seed ensemble):"); print(pd.DataFrame(fx_rows).round(3).to_string())
print(fxs.groupby(level=0).agg(["mean", "std"]).round(1))
pd.DataFrame(fx_rows).to_csv(f"{R}/fixed_T12.csv", index=False)
out["fixed_lambda"] = fx.groupby("model").lam.agg(list).apply(lambda l: sorted(set(l))).to_dict()

# residual diagnostics for CSVB on R29
idx = SETS["R29"]
e = Y[idx] - P.loc[idx, "CSVB"].values
lb = acorr_ljungbox(e, lags=[3, 6], return_df=True)
sw = st.shapiro(e)
arch = het_arch(e, nlags=3)
out["diag"] = {"mean_error": float(e.mean()), "t_bias_p": float(st.ttest_1samp(e, 0).pvalue),
               "ljungbox": lb.to_dict(), "shapiro_p": float(sw.pvalue), "arch_lm_p": float(arch[1]),
               "lag1_autocorr": float(np.corrcoef(e[1:], e[:-1])[0, 1])}
# failure modes: largest absolute errors
big = np.argsort(-np.abs(e))[:5]
out["largest_errors"] = [{"month": months[idx[j]], "actual": float(Y[idx[j]]), "forecast": float(P.loc[idx[j], "CSVB"]),
                          "error": float(e[j]), "naive_error": float(Y[idx[j]] - Y[idx[j] - 1]),
                          "mom_change": float(Y[idx[j]] - Y[idx[j] - 1])} for j in big]
# direction-of-change accuracy
dy = np.sign(Y[idx] - Y[idx - 1]); dp = np.sign(P.loc[idx, "CSVB"].values - Y[idx - 1])
out["direction_accuracy"] = float(np.mean(dy == dp))
# fit times / params
tim = pd.concat([cs.groupby("model").fit_s.mean(), nn.groupby("model").fit_s.mean(), stat.groupby("model").fit_s.mean()])
out["fit_seconds_rolling_mean"] = tim.round(3).to_dict()
out["nn_params"] = nn.groupby("model").n_params.first().to_dict()
json.dump(out, open(f"{R}/forecast_meta.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
P.to_csv(f"{R}/forecasts_rolling_ensemble.csv")
