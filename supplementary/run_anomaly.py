"""Anomaly-branch experiments on the monthly series.

1) Pseudo-label audit: seasonal-deviation labels, positive/negative counts, circularity check.
2) Synthetic injection Monte Carlo: point anomalies of known magnitude are planted in the
   held-out months (37-53); all detectors are fitted on months 1-36 only.
   Reports ROC-AUC and PR-AUC (average precision) per detector / fusion rule, fusion-weight
   sensitivity (Dirichlet sampling), threshold sensitivity, and seed variability.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from csvb_lib import *

OUT = "results"
_, Y = load_monthly()
N = len(Y)
DEV = 36
EVAL = np.arange(DEV, N)          # months 37..53
SEEDS = [42, 43, 44, 45, 46]
KEYS = ["resid", "kl", "ssa", "iforest", "ocsvm", "ae"]
PAPER_W = np.array([0.30, 0.10, 0.20, 0.15, 0.15, 0.10])


class WinAE(nn.Module):
    def __init__(self, W=6, h=3):
        super().__init__()
        self.e, self.d = nn.Linear(W, h), nn.Linear(h, W)

    def forward(self, x):
        return self.d(torch.relu(self.e(x)))


class Detector:
    """CSVB multi-signal anomaly scorer for one seed; everything fitted on y[:DEV]."""

    def __init__(self, seed):
        self.m = CSVB(seed=seed).fit(Y[:DEV])
        self.seed = seed
        W = self.m.cfg["window"]
        self.W = W
        ref_idx = np.arange(W + 2, DEV)          # development months used as calibration reference
        comps = self._components(Y, ref_idx, ref=True)
        self.ref = {k: np.sort(comps[k]) for k in ["resid", "kl", "ssa"]}
        F = np.array(comps["feat"])
        self.fs = RobustScaler().fit(F)
        Fs = self.fs.transform(F)
        self.iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=seed).fit(Fs)
        self.ocsvm = OneClassSVM(nu=0.1, gamma="scale").fit(Fs)
        Wn = np.array(comps["win"])
        torch.manual_seed(seed)
        self.ae = WinAE(W, 3)
        opt = torch.optim.Adam(self.ae.parameters(), lr=1e-2)
        X = torch.tensor(Wn, dtype=torch.float32)
        for _ in range(300):
            opt.zero_grad()
            loss = torch.mean((self.ae(X) - X) ** 2)
            loss.backward()
            opt.step()
        self.ref["iforest"] = np.sort(-self.iforest.score_samples(Fs))
        self.ref["ocsvm"] = np.sort(-self.ocsvm.decision_function(Fs))
        with torch.no_grad():
            self.ref["ae"] = np.sort(((self.ae(X) - X) ** 2).mean(1).numpy())

    def _components(self, y, idx, ref=False):
        out = {k: [] for k in ["resid", "kl", "ssa", "feat", "win", "yhat"]}
        sc = self.m.scaler
        for i in idx:
            yhat, _, _, _, _ = self.m.predict_next(y[:i], return_parts=True)       # forecast from history
            _, _, _, kl, f = self.m.predict_next(y[:i + 1], return_parts=True)    # window incl. current point
            x = sc.t(y[:i + 1])
            dec = ssa(x, self.m.cfg["ssa_L"])
            out["resid"].append(abs(y[i] - yhat))
            out["kl"].append(kl)
            out["ssa"].append(abs(dec["residual"][-1]))
            out["feat"].append(f)
            out["win"].append(x[-self.W:])
            out["yhat"].append(yhat)
        return out

    def scores(self, y, idx):
        c = self._components(y, idx)
        Fs = self.fs.transform(np.array(c["feat"]))
        raw = {"resid": np.array(c["resid"]), "kl": np.array(c["kl"]), "ssa": np.array(c["ssa"]),
               "iforest": -self.iforest.score_samples(Fs), "ocsvm": -self.ocsvm.decision_function(Fs)}
        with torch.no_grad():
            X = torch.tensor(np.array(c["win"]), dtype=torch.float32)
            raw["ae"] = ((self.ae(X) - X) ** 2).mean(1).numpy()
        S = np.column_stack([ecdf(self.ref[k], raw[k]) for k in KEYS])   # percentiles in [0,1]
        return S, np.array(c["yhat"])


def ecdf(ref, x):
    # mid-rank percentile, so a score above every reference value maps to ~1 and ties are handled
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + hi) / (2.0 * len(ref))


def fast_auc_ap(lab, M):
    """Vectorised ROC-AUC and average precision for each column of M (no ties assumed)."""
    lab = np.asarray(lab).astype(bool)
    order = np.argsort(-M, axis=0)
    L = lab[order]                                   # labels sorted by descending score
    tp = np.cumsum(L, 0)
    ranks = np.arange(1, M.shape[0] + 1)[:, None]
    ap = (L * tp / ranks).sum(0) / lab.sum()
    npos, nneg = lab.sum(), (~lab).sum()
    fp_before = np.cumsum(~L, 0)                     # negatives ranked above-or-at each position
    auc = 1 - (L * fp_before).sum(0) / (npos * nneg)
    return auc, ap


def inject(y, idx_pool, k, mag, sigma, rng):
    yc = y.copy()
    while True:
        pos = np.sort(rng.choice(idx_pool, k, replace=False))
        if k == 1 or np.min(np.diff(pos)) >= 2:
            break
    signs = rng.choice([-1.0, 1.0], k)
    yc[pos] += signs * mag * sigma
    lab = np.isin(idx_pool, pos).astype(int)
    return yc, lab


def resid_baselines(yc, idx, ridge_model):
    out = {}
    out["Naive"] = np.array([abs(yc[i] - yc[i - 1]) for i in idx])
    out["SeasonalNaive"] = np.array([abs(yc[i] - yc[i - 12]) for i in idx])
    out["SSA-R"] = np.array([abs(yc[i] - f_ssa(yc[:i])) for i in idx])
    sc, m = ridge_model
    out["Ridge-AR"] = np.array([abs(yc[i] - sc.inv(sc.t(yc[i - 1]) + m.predict(sc.t(yc[i - 6:i]).reshape(1, -1))[0]))
                                for i in idx])
    return out


def main():
    rng = np.random.default_rng(2026)
    res = {}

    # ---------------- 1) pseudo-label audit (original 12-month test period) -------------
    test = np.arange(36, 48)
    d_train = np.abs(Y[12:36] - Y[:24])
    stat = np.abs(Y[test] - Y[test - 12])
    audit = []
    for k in (0.5, 0.75, 1.0, 1.25, 1.5):
        lab = (stat > k * np.median(d_train)).astype(int)
        audit.append({"k": k, "positives": int(lab.sum()), "negatives": int(len(lab) - lab.sum())})
    res["pseudo_label_audit"] = audit
    # labels with 5 positives (as in the submitted manuscript): check circularity
    k5 = [a for a in audit if a["positives"] == 5]
    thr = np.sort(stat)[::-1]
    lab5 = (stat >= thr[4]).astype(int)
    res["pseudo_label_5pos_months"] = [int(i + 1) for i in test[lab5 == 1]]
    res["circularity_snaive_auc"] = float(roc_auc_score(lab5, stat))

    # ---------------- 2) synthetic injection -------------------------------------------
    dets = [Detector(s) for s in SEEDS]
    sigma = 1.4826 * np.median(np.abs(np.diff(Y[:DEV]) - np.median(np.diff(Y[:DEV]))))
    res["sigma_kwh"] = float(sigma)
    from sklearn.linear_model import Ridge
    sc = MinMax().fit(Y[:DEV]); x = sc.t(Y[:DEV])
    X = np.array([x[i - 6:i] for i in range(6, DEV)]); t = x[6:]
    ridge = (sc, Ridge(alpha=1.0).fit(X, t - X[:, -1]))

    # clean-period composite reference for false-alarm thresholds (development months)
    ref_idx = np.arange(dets[0].W + 2, DEV)
    clean_ref = [d.scores(Y, ref_idx)[0] for d in dets]

    dirichlet = rng.dirichlet(np.ones(len(KEYS)), 2000)
    MAGS = [1.5, 2.0, 3.0, 4.0]
    REPS = 200
    K = 2
    rows, wrows, thr_rows, seed_rows = [], [], [], []
    for mag in MAGS:
        dir_auc = np.zeros(len(dirichlet)); dir_ap = np.zeros(len(dirichlet))
        for r in range(REPS):
            yc, lab = inject(Y, EVAL, K, mag, sigma, rng)
            S_all = [d.scores(yc, EVAL)[0] for d in dets]
            S = np.mean(S_all, 0)                       # seed-averaged component percentiles
            rules = {f"single:{k}": S[:, j] for j, k in enumerate(KEYS)}
            rules["CSVB fusion (paper weights)"] = S @ PAPER_W
            rules["Equal-weight fusion"] = S.mean(1)
            rules["Max fusion"] = S.max(1)
            for name, v in resid_baselines(yc, EVAL, ridge).items():
                rules[f"resid:{name}"] = v
            for name, v in rules.items():
                rows.append({"mag": mag, "rep": r, "rule": name, "auc": roc_auc_score(lab, v),
                             "ap": average_precision_score(lab, v)})
            Dw = S @ dirichlet.T
            a, p = fast_auc_ap(lab, Dw)
            dir_auc += a / REPS
            dir_ap += p / REPS
            # seed variability of the paper-weight fusion
            for s, Ss in zip(SEEDS, S_all):
                seed_rows.append({"mag": mag, "rep": r, "seed": s, "auc": roc_auc_score(lab, Ss @ PAPER_W),
                                  "ap": average_precision_score(lab, Ss @ PAPER_W)})
            # threshold sensitivity: false-alarm-rate thresholds from clean development months
            comp_ref = np.mean([c @ PAPER_W for c in clean_ref], 0)
            for q in (0.80, 0.85, 0.90, 0.95):
                tau = np.quantile(comp_ref, q)
                fl = (S @ PAPER_W > tau).astype(int)
                thr_rows.append({"mag": mag, "rep": r, "q": q, "f1": f1_score(lab, fl, zero_division=0),
                                 "precision": precision_score(lab, fl, zero_division=0),
                                 "recall": recall_score(lab, fl, zero_division=0), "flags": int(fl.sum())})
        for j in range(len(dirichlet)):
            wrows.append({"mag": mag, "j": j, **{f"w_{k}": dirichlet[j, i] for i, k in enumerate(KEYS)},
                          "auc": dir_auc[j], "ap": dir_ap[j]})
        print("mag", mag, "done", flush=True)

    pd.DataFrame(rows).to_csv(f"{OUT}/anom_inject.csv", index=False)
    pd.DataFrame(wrows).to_csv(f"{OUT}/anom_weights.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(f"{OUT}/anom_threshold.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(f"{OUT}/anom_seeds.csv", index=False)
    json.dump(res, open(f"{OUT}/anom_meta.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
