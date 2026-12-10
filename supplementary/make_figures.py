"""Figures for the revised manuscript (IEEE single-column width ~3.5 in, double ~7.2 in)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from csvb_lib import *

R = "results"
F = "figures"
import os; os.makedirs(F, exist_ok=True)
import os
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
months, Y = load_monthly()
N = len(Y)
INK, GREY = "#222222", "#9a9a9a"
C1, C2, C3, C4 = "#1f5fa8", "#c2492f", "#3a8f4b", "#8a5fb0"

# Fig A: SSA eigenvalue spectrum and w-correlation (L=12, months 1-36)
x = MinMax().fit(Y[:36]).t(Y[:36])
s, W = w_correlation(x, 12, 8)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
share = 100 * s ** 2 / np.sum(s ** 2)
ax[0].bar(np.arange(1, 13), share[:12], color=[C1] + [C2] * 2 + [GREY] * 9)
ax[0].set_yscale("log"); ax[0].set_xlabel("Eigentriple"); ax[0].set_ylabel("Variance share (%)")
ax[0].set_title("(a) SSA spectrum, L = 12", loc="left")
im = ax[1].imshow(np.abs(W), cmap="Greys", vmin=0, vmax=1)
ax[1].set_xticks(range(8)); ax[1].set_yticks(range(8))
ax[1].set_xticklabels(range(1, 9)); ax[1].set_yticklabels(range(1, 9))
ax[1].set_title("(b) |w-correlation|", loc="left")
plt.colorbar(im, ax=ax[1], fraction=0.046)
fig.savefig(f"{F}/fig_ssa_spectrum.png"); plt.close(fig)

# Fig B: rolling-origin forecasts
P = pd.read_csv(f"{R}/forecasts_rolling_ensemble.csv", index_col=0)
idx = P.index.values
fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.plot(range(N), Y / 1e3, color=INK, lw=1.4, label="Observed")
for m, c, ls in [("CSVB", C1, "-"), ("Naive", C2, "--"), ("SSA-R", C3, ":"), ("SARIMA", C4, "-.")]:
    ax.plot(idx, P[m] / 1e3, color=c, ls=ls, label=m)
ax.axvspan(23.5, 35.5, color="#eeeeee", zorder=0)
ax.axvline(47.5, color=GREY, lw=0.6)
ax.text(29.5, ax.get_ylim()[1] * 0.995, "2024", ha="center", va="top", color=GREY)
ax.text(41.5, ax.get_ylim()[1] * 0.995, "2025 (original test)", ha="center", va="top", color=GREY)
ax.text(50.5, ax.get_ylim()[1] * 0.995, "2026", ha="center", va="top", color=GREY)
ticks = list(range(0, N, 6))
ax.set_xticks(ticks); ax.set_xticklabels([months[t] for t in ticks])
ax.set_ylabel("Electricity (MWh)"); ax.legend(ncol=5, loc="lower left")
fig.savefig(f"{F}/fig_rolling_forecasts.png"); plt.close(fig)

# Fig C: per-seed ablation (R29)
cs = pd.read_csv(f"{R}/fc_csvb.csv")
rows = []
for (m, sd), g in cs[cs.i >= 24].groupby(["model", "seed"]):
    g = g.set_index("i").loc[range(24, N)]
    rows.append((m, sd, np.sqrt(np.mean((Y[24:] - g.yhat) ** 2)), np.sqrt(np.mean((Y[24:] - g.nn) ** 2))))
d = pd.DataFrame(rows, columns=["model", "seed", "rmse", "rmse_nn"])
arms = [("CSVB", "rmse"), ("BiLSTM->LSTM", "rmse"), ("-VAE", "rmse"), ("CSVB", "rmse_nn"), ("-SSA", "rmse")]
labels = ["CSVB (full)", "BiLSTM→LSTM", "−VAE", "−TrendBlend", "−SSA"]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for k, (m, col) in enumerate(arms):
    v = d[d.model == m][col].values / 1e3
    ax.scatter(np.full(len(v), k) + np.linspace(-.12, .12, len(v)), v, s=12, color=C1 if k == 0 else GREY)
    ax.hlines(v.mean(), k - .25, k + .25, color=INK)
naive = np.sqrt(np.mean((Y[24:] - Y[23:-1]) ** 2)) / 1e3
ax.axhline(naive, color=C2, ls="--", lw=0.8); ax.text(4.4, naive, "Naive", color=C2, va="bottom", ha="right")
ax.set_xticks(range(5)); ax.set_xticklabels(labels, rotation=20)
ax.set_ylabel("RMSE (MWh), 29 rolling origins")
fig.savefig(f"{F}/fig_ablation_seeds.png"); plt.close(fig)

# Fig D: anomaly AUC/AP vs magnitude
a = pd.read_csv(f"{R}/anom_inject.csv")
show = [("single:resid", "CSVB residual only", C1, "-"), ("CSVB fusion (paper weights)", "CSVB six-signal fusion", C4, "-"),
        ("Equal-weight fusion", "Equal-weight fusion", C4, ":"), ("resid:SSA-R", "SSA-R residual", C3, "--"),
        ("resid:Naive", "Naive residual", C2, "--"), ("single:kl", "KL signal only", GREY, ":")]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
for rule, lab, c, ls in show:
    g = a[a.rule == rule].groupby("mag")
    for j, met in enumerate(["auc", "ap"]):
        mu, se = g[met].mean(), g[met].std() / np.sqrt(g[met].count())
        ax[j].errorbar(mu.index, mu.values, yerr=1.96 * se.values, color=c, ls=ls, marker="o", ms=3, capsize=2, label=lab)
ax[0].axhline(0.5, color=GREY, lw=0.5); ax[1].axhline(2 / 17, color=GREY, lw=0.5)
ax[0].set_ylabel("ROC-AUC"); ax[1].set_ylabel("PR-AUC (average precision)")
for j in range(2):
    ax[j].set_xlabel("Injected magnitude (robust σ of monthly change)"); ax[j].set_xticks([1.5, 2, 3, 4])
ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left")
ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.savefig(f"{F}/fig_anomaly_injection.png"); plt.close(fig)

# Fig E: fusion-weight sensitivity at 3 sigma
w = pd.read_csv(f"{R}/anom_weights.csv"); w = w[w.mag == 3.0]
pw = a[(a.rule == "CSVB fusion (paper weights)") & (a.mag == 3.0)].auc.mean()
fig, ax = plt.subplots(figsize=(3.5, 2.3))
ax.scatter(w.w_resid, w.auc, s=3, color=GREY, alpha=.5)
ax.scatter([0.30], [pw], color=C4, s=30, marker="D", label="Submitted weights")
ax.set_xlabel("Weight on forecast-residual signal"); ax.set_ylabel("Mean ROC-AUC (3σ)")
ax.legend(loc="lower right")
fig.savefig(f"{F}/fig_weight_sensitivity.png"); plt.close(fig)

# Fig F: lambda per origin
lam = cs[cs.model == "CSVB"].groupby("i").lam.agg(["mean", "min", "max"])
fig, ax = plt.subplots(figsize=(3.5, 2.0))
ax.fill_between(lam.index, lam["min"], lam["max"], color="#dde6f2")
ax.plot(lam.index, lam["mean"], color=C1, marker="o", ms=2.5)
ax.axhline(0.6, color=C2, ls="--", lw=0.8); ax.text(lam.index[-1], 0.62, "submitted λ = 0.6", color=C2, ha="right", va="bottom")
ticks = list(range(24, N, 6)); ax.set_xticks(ticks); ax.set_xticklabels([months[t] for t in ticks])
ax.set_ylabel("Validation-selected λ"); ax.set_ylim(-.05, 1.05)
fig.savefig(f"{F}/fig_lambda_stability.png"); plt.close(fig)

# Fig G: recursive
rc = pd.read_csv(f"{R}/recursive.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.plot(range(N), Y / 1e3, color=INK, lw=1.2, label="Observed")
for m, c, ls in [("CSVB recursive (SSA re-applied, lambda=selected)", C1, "-"),
                 ("CSVB recursive (SSA re-applied, lambda=0.0)", C4, ":"), ("Naive (flat)", C2, "--")]:
    g = rc[rc.model == m]
    ax.plot(35 + g.h.values, g.yhat / 1e3, color=c, ls=ls,
            label={"CSVB recursive (SSA re-applied, lambda=selected)": "CSVB (selected λ)",
                   "CSVB recursive (SSA re-applied, lambda=0.0)": "Neural path only (λ = 0)",
                   "Naive (flat)": "Naive"}[m])
ax.set_xlim(24, 48); ticks = list(range(24, 48, 6)); ax.set_xticks(ticks); ax.set_xticklabels([months[t] for t in ticks])
ax.set_ylabel("Electricity (MWh)"); ax.legend(loc="lower left", fontsize=7)
fig.savefig(f"{F}/fig_recursive.png"); plt.close(fig)
print("figures written")
