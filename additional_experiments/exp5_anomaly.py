
"""Experiment 5: adaptive (rolling median/MAD) residual standardisation vs the paper's static
percentile scores, under the paper's synthetic-injection protocol (plant: Table VII; Building 676: Table X)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csvb_exp as X
F = X.F
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

def adaptive(e, idx, win):
    """A_t = |e_t - median(e_past)| / (1.4826*MAD(e_past) + eps), e_past = the `win` residuals before t."""
    out = []
    for i in idx:
        p = e[i - win:i]; med = np.median(p); mad = np.median(np.abs(p - med))
        out.append(abs(e[i] - med) / (1.4826 * mad + 1e-6 * (abs(med) + 1)))
    return np.array(out)

def signed_resid(models, y, idx, fc=None):
    """Signed one-step residual y_i - mean_s forecast_s(y[:i]) for each i in idx."""
    return {i: y[i] - np.mean([m.predict_next(y[:i]) for m in models]) for i in idx}

def run(kind, seeds, reps, mags=(1.5, 2.0, 3.0, 4.0), win=None, out=None):
    if kind == "plant":
        labels, Y, D = X.load_plant(); Y = Y[:53]; dev = 36; m = 12; k = 2
        EV = np.arange(dev, len(Y)); win = win or 12
        dets = [F.AnomalyDetector(Y, dev, s) for s in seeds]
        dY = np.diff(Y[:dev]); sigma = 1.4826 * np.median(np.abs(dY - np.median(dY)))
        ssaf = lambda h: F.f_ssa(h)
    else:
        Y = pd.read_csv(os.path.join(X.SRC, "ASHRAE_building676_data1_clean.csv")).EnergyUsage.to_numpy(float)
        dev = 310; m = 7; k = 4; EV = np.arange(dev, len(Y)); win = win or 28
        dets = [F.DailyDetector(Y, dev, s) for s in seeds]
        d7 = Y[m:dev] - Y[:dev - m]; sigma = 1.4826 * np.median(np.abs(d7 - np.median(d7)))
        ssaf = lambda h: F.f_ssa(h, 14, 5)
    W8 = np.array((0.30, 0.10, 0.20, 0.15, 0.15, 0.10))
    ref = np.mean([d.scores(Y, np.arange(d.W + 2, dev)) for d in dets], 0)   # development reference (paper)
    models = [d.m for d in dets]
    allidx = np.arange(EV[0] - win, len(Y))

    def score_all(yc):
        S = np.mean([d.scores(yc, EV) for d in dets], 0)
        r = signed_resid(models, yc, allidx)
        ec = np.zeros(len(yc)); ec[allidx] = [r[i] for i in allidx]
        en = np.zeros(len(yc)); en[1:] = yc[1:] - yc[:-1]
        es = np.zeros(len(yc)); es[allidx] = [yc[i] - ssaf(yc[:i]) for i in allidx]
        rules = {"CSVB residual (static percentile, paper)": S[:, 0], "Six-signal fusion (paper weights)": S @ W8,
                 "Naive residual": np.abs(en[EV]), "SSA-R residual": np.abs(es[EV]),
                 "CSVB residual, adaptive MAD": adaptive(ec, EV, win),
                 "Naive residual, adaptive MAD": adaptive(en, EV, win),
                 "SSA-R residual, adaptive MAD": adaptive(es, EV, win)}
        return rules
    # label-free thresholds: static rules at development quantile q; adaptive rules at a fixed A > c
    thr_static = {"CSVB residual (static percentile, paper)": {q: np.quantile(ref[:, 0], q) for q in (0.90, 0.95)},
                  "Six-signal fusion (paper weights)": {q: np.quantile(ref @ W8, q) for q in (0.90, 0.95)}}
    thr_adapt = (2.5, 3.0, 3.5)
    def flags(rules):
        f = {}
        for nm, th in thr_static.items():
            for q, t in th.items(): f[(nm, f"dev q={q:.2f}")] = rules[nm] > t
        for nm in ("CSVB residual, adaptive MAD", "Naive residual, adaptive MAD", "SSA-R residual, adaptive MAD"):
            for c in thr_adapt: f[(nm, f"A > {c}")] = rules[nm] > c
        return f
    # clean evaluation period: how many months/days are flagged with no injection at all
    clean = [dict(rule=a, threshold=b, flags=int(v.sum()), n=len(EV)) for (a, b), v in flags(score_all(Y.copy())).items()]
    rng = np.random.default_rng(2026); rows, th = [], []
    for mag in mags:
        for r in range(reps):
            while True:
                pos = np.sort(rng.choice(EV, k, replace=False))
                if np.min(np.diff(pos)) >= 2: break
            yc = Y.copy(); yc[pos] += rng.choice([-1.0, 1.0], len(pos)) * mag * sigma
            if kind != "plant": yc = np.maximum(yc, 0.0)
            lab = np.isin(EV, pos).astype(int)
            rules = score_all(yc)
            for nm, v in rules.items():
                rows.append(dict(mag=mag, rep=r, rule=nm, auc=roc_auc_score(lab, v), ap=average_precision_score(lab, v)))
            for (nm, t), fl in flags(rules).items():
                th.append(dict(mag=mag, rep=r, rule=nm, threshold=t, flags=int(fl.sum()), fp=int((fl & (lab == 0)).sum()),
                               precision=precision_score(lab, fl, zero_division=0), recall=recall_score(lab, fl, zero_division=0),
                               f1=f1_score(lab, fl, zero_division=0)))
        print(kind, "magnitude", mag, "done", flush=True)
    R = pd.DataFrame(rows); T = pd.DataFrame(th); Cl = pd.DataFrame(clean)
    if out:
        R.to_csv(f"{out}/exp5_{kind}_auc.csv", index=False); T.to_csv(f"{out}/exp5_{kind}_thresholds.csv", index=False)
        Cl.to_csv(f"{out}/exp5_{kind}_clean.csv", index=False)
    return float(sigma), R, T, Cl
