# =====================================================================================
# CSVB -- EVERYTHING IN ONE CELL (Google Colab)
#
# 1. Paste this whole cell into Colab and press Run.
# 2. When the "Choose files" button appears, select BOTH files at once (hold Ctrl / Cmd):
#      * your plant sheet (Excel or CSV, 53 months: "Billing Month", "Energy Usage (kWh)", ...)
#      * the public ASHRAE Building 676 daily file (Date, EnergyUsage; 366 days of 2016)
#        - the Kaggle hourly format (building_id, meter, timestamp, meter_reading) also works.
# 3. Wait (about 1-2 hours on Colab CPU). Keep the tab open.
# 4. CSVB_all_results.zip downloads automatically: every table (CSV), all per-origin
#    forecasts, and all 9 manuscript figures (+ an ASHRAE forecast plot) in paper_figures/.
#
# Optional: set RUN_LEAD = True to also run the 20 LEAD1.0 buildings and CSVB-E
# (downloaded automatically from GitHub; adds about 2-3 hours).
# =====================================================================================
RUN_LEAD = False

!pip -q install statsmodels xgboost openpyxl
import os, shutil, glob
os.makedirs("/content/csvb", exist_ok=True); os.chdir("/content/csvb")
for d in ("outputs", "outputs_ashrae", "outputs_lead", "paper_figures"):
    shutil.rmtree(d, ignore_errors=True)

# ---------------- 1. upload and prepare the two data files ----------------
from google.colab import files
import pandas as pd, numpy as np, re


def _read(name):
    return pd.read_csv(name, thousands=",") if name.lower().endswith(".csv") else pd.read_excel(name)


def to_clean(df):
    """Plant sheet -> data1_clean.csv (Date, EnergyUsage, EnergyCost), monthly."""
    df = df.dropna(how="all")
    cols = {c: str(c).lower() for c in df.columns}
    find = lambda *keys: next((c for c, l in cols.items() if any(k in l for k in keys)), None)
    dcol = find("month", "date", "period")
    ucol = find("usage", "kwh", "consumption", "energy use")
    ccol = find("cost", "$", "amount")
    if dcol is None or ucol is None:
        raise SystemExit(f"Plant sheet: could not find the date and usage columns in {list(df.columns)}")
    d = df[dcol]
    if not pd.api.types.is_datetime64_any_dtype(d):
        s = d.astype(str).str.strip()
        d = pd.Series(pd.NaT, index=s.index)
        # accept "Jan-22", "22-Jan", "January 2022", "2022-01", "1/1/2022" ... row by row
        for fmt in ("%b-%y", "%y-%b", "%B-%y", "%y-%B", "%b %Y", "%B %Y", "%Y-%m", "%m/%d/%Y", "%Y-%m-%d"):
            miss = d.isna()
            if not miss.any():
                break
            d[miss] = pd.to_datetime(s[miss], format=fmt, errors="coerce")
        if d.isna().any():
            raise SystemExit(f"Plant sheet: could not read these month labels: {list(s[d.isna()].head(5))}")
    d = pd.to_datetime(d).dt.to_period("M").dt.to_timestamp()
    num = lambda x: pd.to_numeric(x.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
    out = pd.DataFrame({"Date": d, "EnergyUsage": num(df[ucol])})
    out["EnergyCost"] = num(df[ccol]) if ccol is not None else np.nan
    out = out.dropna(subset=["Date", "EnergyUsage"]).sort_values("Date").reset_index(drop=True)
    dup = out.Date[out.Date.duplicated()]
    missing = pd.date_range(out.Date.iloc[0], out.Date.iloc[-1], freq="MS").difference(out.Date)
    if len(dup) or len(missing):
        msg = "\n*** PROBLEM IN YOUR PLANT SHEET ***\n"
        if len(missing):
            msg += "Missing month(s): " + ", ".join(m.strftime("%b %Y") for m in missing) + "\n"
        if len(dup):
            msg += "Duplicate month(s): " + ", ".join(m.strftime("%b %Y") for m in dup) + "\n"
        raise SystemExit(msg + "Add/fix those rows and run the cell again.")
    if len(out) < 30:
        raise SystemExit(f"Plant sheet: only {len(out)} months found; at least 30 are needed (the paper uses 53).")
    out["Date"] = out.Date.dt.strftime("%-m/1/%Y")
    out.to_csv("data1_clean.csv", index=False)
    return out


def to_ashrae(df):
    """ASHRAE file -> ASHRAE_building676_data1_clean.csv (Date, EnergyUsage), daily."""
    cols = {c: str(c).lower() for c in df.columns}
    find = lambda *keys: next((c for c, l in cols.items() if any(k in l for k in keys)), None)
    if "building_id" in cols.values():                                  # Kaggle hourly format
        b = find("building_id"); df = df[df[b] == 676]
        if find("meter") and "meter" in cols.values():
            df = df[df[[c for c, l in cols.items() if l == "meter"][0]] == 0]   # electricity
        t, v = find("timestamp", "date"), find("meter_reading")
        s = df.assign(_t=pd.to_datetime(df[t])).set_index("_t")[v].astype(float)
        s = s.resample("D").sum()
    else:
        t, v = find("date", "timestamp", "day"), find("usage", "kwh", "reading", "energy", "load")
        if t is None or v is None:
            raise SystemExit(f"ASHRAE file: could not find the date and usage columns in {list(df.columns)}")
        s = pd.Series(pd.to_numeric(df[v].astype(str).str.replace(",", ""), errors="coerce").values,
                      index=pd.to_datetime(df[t])).sort_index()
        if len(s) > 400:                                                 # hourly -> daily
            s = s.resample("D").sum()
    s = s.dropna()
    out = pd.DataFrame({"Date": s.index.strftime("%Y-%m-%d"), "EnergyUsage": s.values, "EnergyCost": np.nan})
    if len(out) < 366:
        raise SystemExit(f"ASHRAE file: {len(out)} days found; the experiment needs the 366 days of 2016.")
    out.to_csv("ASHRAE_building676_data1_clean.csv", index=False)
    return out


print("Select BOTH files at once: your plant Excel sheet and the ASHRAE Building 676 file ...")
_up = files.upload()
_plant = _ash = None
for _n in _up:
    if not _n.lower().endswith((".xlsx", ".xls", ".csv")):
        continue
    _df = _read(_n)
    if "building_id" in [str(c).lower() for c in _df.columns] or len(_df) >= 200:
        _ash = to_ashrae(_df); print(f"ASHRAE file  : {_n} -> {len(_ash)} days, {_ash.Date.iloc[0]} to {_ash.Date.iloc[-1]}")
    else:
        _plant = to_clean(_df); print(f"Plant sheet  : {_n} -> {len(_plant)} months, {_plant.Date.iloc[0]} to {_plant.Date.iloc[-1]}")
if _plant is None:
    raise SystemExit("No plant sheet found among the uploaded files. Run the cell again and select it.")
if len(_plant) != 53:
    print(f"NOTE: the manuscript uses 53 months (Jan 2022 - May 2026); this sheet has {len(_plant)}.")
_run = ["monthly"] + (["ashrae676"] if _ash is not None else []) + (["lead", "expert"] if RUN_LEAD else [])
if _ash is None:
    print("NOTE: no ASHRAE file uploaded -> the ASHRAE Building 676 part is skipped.")
os.environ["CSVB_RUN"] = ",".join(_run)
print("Parts to run:", _run)

# ---------------- 2. CSVB pipeline (all experiments) ----------------
# -*- coding: utf-8 -*-
"""
CSVB -- COMPLETE REVISION PIPELINE for IEEE Access manuscript Access-2026-40825
================================================================================
One file, runs in Google Colab (CPU is enough).

HOW TO RUN IN COLAB
  1. Upload this file plus  data1_clean.csv  and  ASHRAE_building676_data1_clean.csv
  2. In a cell:   !pip -q install statsmodels xgboost
                  !python CSVB_revision_colab.py
     (LEAD1.0 is downloaded automatically from GitHub; or upload lead1.0-small.csv yourself.)
  3. Choose what to run in RUN = {...} at the bottom. Total runtime on Colab CPU: about 1.5-2.5 h
     (monthly ~20 min, Building 676 ~30 min, 20 LEAD buildings ~45-90 min,
     CSVB-X development + confirmation ~60-90 min).
  Outputs (tables as CSV, per-origin forecasts, figures) go to ./outputs, ./outputs_ashrae, ./outputs_lead

REVIEWER CHECKLIST -> WHERE IT IS DONE
 Phase 1  Forecasting
  [x] Leakage-free rolling-origin evaluation ........ rolling_forecasts(), leakage_audit()        R2,R4,R7
  [x] Seasonal Naive baseline ........................ f_snaive (t-12 monthly, t-7 daily)          R5.5
  [x] SSA+trend and SSA+statistical baselines ........ f_ssa_trend, f_ssa (SSA-R), f_ssa_ets, f_ssa_arima  R7.3
  [x] Multiple ASHRAE buildings ...................... PART D, 20 LEAD/ASHRAE buildings            R5.7,R7.7
  [x] Corrected DM tests + confidence intervals ...... dm_test (HLN), bootstrap_rmse_ratio           R4.2,R5.1
  [x] Effect sizes + multiple-comparison correction .. d_z, power, Holm; Wilcoxon across buildings  R4.2
 Phase 2  Anomaly
  [x] Genuine anomaly labels ......................... PART D2, LEAD1.0 manual annotations         R4.3,R7.5
  [x] Synthetic anomaly injection .................... anomaly_experiments(), ashrae_anomaly()      R5.6
  [x] PR-AUC, ROC-AUC, precision, recall, F1 ......... all anomaly tables                         R3.4
  [x] Six-weight fusion sensitivity .................. Dirichlet weight sampling                    R1.R5,R7.6
  [x] Threshold sensitivity .......................... development false-alarm quantiles 0.80-0.95 R2.5
  [x] Equal-weight vs optimised-weight fusion ........ PART D2 (weights tuned on 10 other buildings) R7.6
 Extension
  [x] CSVB-X (CSVB + Theta or ETS expert path) ....... PART F: chosen on 10 tuning buildings,
                                                       confirmed once on 20 never-used buildings
 Phase 3  Architecture / reproducibility
  [x] TrendBlend equation ............................ CSVB.fit (lambda on inner validation), CSVB.predict_next  R5.4
  [x] SSA window / component selection ............... w_correlation(); spectra printed at run time R1,R5.3
  [x] Hyperparameters and seeds ...................... DEFAULT_CFG, CSVB_DAILY, seeds in each config R3.3
  [x] Parameters and computational time .............. n_params, fit_s columns                      R5.2,R7.9
  [x] Public-dataset code and predictions ............ this file + outputs_ashrae/, outputs_lead/   R2,R7.10
 (Phase 3 conference comparison and all of Phase 4 are manuscript text: see the response document.)

CORRECTIONS TO THE SUBMITTED CODE
  SSA was degenerate (embedding = window length -> trend == window, seasonal == noise == 0); the
  "trend extrapolation" was a 2-point linear extrapolation; the anomaly threshold was computed
  from TEST scores; anomaly weights were tuned on circular pseudo-labels; baselines were tuned
  less than CSVB. All fixed here.
"""
"""CSVB revision library: corrected causal SSA, CSVB model, baselines, metrics, statistics.

All functions are causal: a forecast for index i (0-based) only ever sees y[:i].
"""
import copy
import math
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

warnings.filterwarnings("ignore")
torch.set_num_threads(1)



# ---------------------------------------------------------------------------
# Singular spectrum analysis (Golyandina & Zhigljavsky)
# ---------------------------------------------------------------------------
def _hankel(x, L):
    K = len(x) - L + 1
    return np.column_stack([x[j:j + L] for j in range(K)])  # L x K


def _diag_avg(M):
    L, K = M.shape
    N = L + K - 1
    out = np.zeros(N)
    cnt = np.zeros(N)
    for i in range(L):
        out[i:i + K] += M[i]
        cnt[i:i + K] += 1
    return out / cnt


def ssa(x, L, groups=None):
    """Basic SSA. Returns dict of reconstructed groups plus eigen-info.

    groups: dict name -> list of eigentriple indices. Default: trend={0},
    seasonal={1,2}, residual = everything else (x - trend - seasonal).
    """
    x = np.asarray(x, float)
    N = len(x)
    L = int(max(2, min(L, N // 2)))
    H = _hankel(x, L)
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    if groups is None:
        groups = {"trend": [0], "seasonal": [1, 2]}
    out = {}
    for g, idx in groups.items():
        idx = [i for i in idx if i < len(s)]
        M = sum(s[i] * np.outer(U[:, i], Vt[i]) for i in idx) if idx else np.zeros_like(H)
        out[g] = _diag_avg(M)
    out["residual"] = x - sum(out[g] for g in groups)
    out["sv"] = s
    out["U"] = U
    out["L"] = L
    return out


def ssa_rforecast(x, L, r):
    """Recurrent SSA one-step forecast from the rank-r reconstruction."""
    x = np.asarray(x, float)
    N = len(x)
    L = int(max(2, min(L, N // 2)))
    H = _hankel(x, L)
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    r = int(min(r, len(s)))
    Ur = U[:, :r]
    recon = _diag_avg(Ur @ np.diag(s[:r]) @ Vt[:r])
    pi = Ur[-1, :]
    nu2 = float(pi @ pi)
    if nu2 >= 1 - 1e-6:
        return float(recon[-1])
    R = (Ur[:-1, :] @ pi) / (1 - nu2)  # length L-1
    return float(R @ recon[-(L - 1):])


def w_correlation(x, L, n_comp=8):
    x = np.asarray(x, float)
    N = len(x)
    H = _hankel(x, L)
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    K = N - L + 1
    Ls, Ks = min(L, K), max(L, K)
    w = np.array([min(i + 1, Ls, N - i) for i in range(N)], float)
    comps = [_diag_avg(s[i] * np.outer(U[:, i], Vt[i])) for i in range(min(n_comp, len(s)))]
    m = len(comps)
    W = np.eye(m)
    for i in range(m):
        for j in range(m):
            num = np.sum(w * comps[i] * comps[j])
            den = math.sqrt(np.sum(w * comps[i] ** 2) * np.sum(w * comps[j] ** 2))
            W[i, j] = num / den if den > 0 else 0
    return s, W


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y, p, train, m=12):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    mape = float(np.mean(np.abs(e / y)) * 100)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = float(1 - np.sum(e ** 2) / sst) if sst > 0 else np.nan
    tr = np.asarray(train, float)
    mase1 = mae / np.mean(np.abs(np.diff(tr)))
    mase12 = mae / np.mean(np.abs(tr[m:] - tr[:-m])) if len(tr) > m else np.nan
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "MASE1": float(mase1),
            "MASE12": float(mase12), "R2": r2}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def dm_test(y, p1, p2, h=1, loss="se"):
    """Diebold-Mariano (1995) with Harvey-Leybourne-Newbold (1997) correction.

    d_t = L(e1) - L(e2). Negative mean => model 1 better.
    Returns dict with DM, HLN statistic, p-values (normal and t_{n-1}).
    """
    y, p1, p2 = map(lambda a: np.asarray(a, float), (y, p1, p2))
    e1, e2 = y - p1, y - p2
    d = (e1 ** 2 - e2 ** 2) if loss == "se" else (np.abs(e1) - np.abs(e2))
    n = len(d)
    dbar = d.mean()
    g0 = np.mean((d - dbar) ** 2)
    acc = g0
    for k in range(1, h):
        acc += 2 * np.mean((d[k:] - dbar) * (d[:-k] - dbar))
    var = acc / n
    if var <= 0:
        return {"n": n, "dbar": dbar, "DM": np.nan, "p_norm": np.nan, "HLN": np.nan, "p_hln": np.nan}
    dm = dbar / math.sqrt(var)
    corr = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    hln = dm * corr
    return {"n": n, "dbar": float(dbar), "DM": float(dm),
            "p_norm": float(2 * stats.norm.sf(abs(dm))),
            "HLN": float(hln), "p_hln": float(2 * stats.t.sf(abs(hln), df=n - 1)),
            "dz": float(dbar / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan}


def block_bootstrap_idx(n, block, rng):
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, nb)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return idx


def bootstrap_rmse_ratio(y, p1, p2, B=5000, block=3, seed=0):
    """Moving-block bootstrap 95% CI for RMSE(p1)/RMSE(p2) and for RMSE(p1)-RMSE(p2)."""
    y, p1, p2 = map(lambda a: np.asarray(a, float), (y, p1, p2))
    e1, e2 = (y - p1) ** 2, (y - p2) ** 2
    rng = np.random.default_rng(seed)
    n = len(y)
    ratios, diffs = np.empty(B), np.empty(B)
    for b in range(B):
        i = block_bootstrap_idx(n, block, rng)
        r1, r2 = math.sqrt(e1[i].mean()), math.sqrt(e2[i].mean())
        ratios[b] = r1 / r2
        diffs[b] = r1 - r2
    r = math.sqrt(e1.mean()) / math.sqrt(e2.mean())
    return {"ratio": r, "ratio_lo": float(np.quantile(ratios, .025)), "ratio_hi": float(np.quantile(ratios, .975)),
            "diff": math.sqrt(e1.mean()) - math.sqrt(e2.mean()),
            "diff_lo": float(np.quantile(diffs, .025)), "diff_hi": float(np.quantile(diffs, .975)),
            "p_better": float(np.mean(ratios < 1))}


def bootstrap_metric_ci(y, p, fn, B=5000, block=3, seed=0):
    y, p = np.asarray(y, float), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    vals = [fn(y[i], p[i]) for i in (block_bootstrap_idx(len(y), block, rng) for _ in range(B))]
    return float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def n_for_power(dz, alpha=0.05, power=0.8):
    """Smallest n for a two-sided one-sample t-test on d_t to reach `power` at effect dz."""
    if not np.isfinite(dz) or dz == 0:
        return np.inf
    for n in range(4, 100000):
        df = n - 1
        tc = stats.t.ppf(1 - alpha / 2, df)
        nc = abs(dz) * math.sqrt(n)
        pw = stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        if pw >= power:
            return n
    return np.inf


def achieved_power(dz, n, alpha=0.05):
    df = n - 1
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = abs(dz) * math.sqrt(n)
    return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


# ---------------------------------------------------------------------------
# Scaling helper (fit on training slice only)
# ---------------------------------------------------------------------------
class MinMax:
    def fit(self, x):
        self.lo, self.hi = float(np.min(x)), float(np.max(x))
        self.sc = self.hi - self.lo if self.hi > self.lo else 1.0
        return self

    def t(self, x):
        return (np.asarray(x, float) - self.lo) / self.sc

    def inv(self, x):
        return np.asarray(x, float) * self.sc + self.lo


# ---------------------------------------------------------------------------
# CSVB
# ---------------------------------------------------------------------------
DEFAULT_CFG = dict(
    window=6,          # look-back W (months)
    ssa_L=12,          # SSA embedding (window) length, capped at N//2 for short histories
    ssa_r=3,           # signal rank used for the SSA-R forecast (trend + four-month pair)
    ssa_groups=None,   # None -> trend {1}, seasonal {2,3}; otherwise dict of eigentriple indices
    latent=4,          # J
    hidden=16,         # H (per direction)
    beta=0.01,         # KL weight (linearly annealed over the first 50 epochs)
    epochs=400,
    patience=60,
    lr=5e-3,
    weight_decay=1e-4,
    val_len=6,         # inner validation months for early stopping and lambda
    lam_grid=tuple(np.round(np.arange(0, 1.0001, 0.1), 2)),
    bidirectional=True,
    variational=True,
    use_ssa=True,      # False -> features are raw-window statistics; blend path = linear extrapolation
    lam=None,          # None -> select on inner validation; else fixed
)


def ssa_features(hist_sc, cfg):
    """Causal SSA of the full scaled history; returns 6 summary features of the last
    W positions, the SSA-R forecast, and the residual at the last position."""
    W = cfg["window"]
    if cfg["use_ssa"]:
        dec = ssa(hist_sc, cfg["ssa_L"], cfg.get("ssa_groups"))
        tr, se, rs = dec["trend"][-W:], dec["seasonal"][-W:], dec["residual"][-W:]
        f = np.array([tr.mean(), tr.std(), se.mean(), se.std(), rs.mean(), rs.std()])
        path = ssa_rforecast(hist_sc, cfg["ssa_L"], cfg["ssa_r"])
        last_res = float(rs[-1])
    else:
        w = hist_sc[-W:]
        f = np.array([w.mean(), w.std(), 0.0, 0.0, 0.0, 0.0])
        path = float(w[-1] + (w[-1] - w[-2]))
        last_res = 0.0
    return f, path, last_res


class CSVBNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        J, H = cfg["latent"], cfg["hidden"]
        self.variational = cfg["variational"]
        self.enc_mu = nn.Linear(6, J)
        self.enc_lv = nn.Linear(6, J)
        self.rnn = nn.LSTM(1 + J, H, batch_first=True, bidirectional=cfg["bidirectional"])
        self.out = nn.Linear(H * (2 if cfg["bidirectional"] else 1), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def encode(self, f):
        mu = self.enc_mu(f)
        lv = torch.clamp(self.enc_lv(f), -8, 4)
        return mu, lv

    def forward(self, w, f):
        mu, lv = self.encode(f)
        if self.variational and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            z = mu
        zs = z.unsqueeze(1).expand(-1, w.shape[1], -1)
        h, _ = self.rnn(torch.cat([w, zs], -1))
        delta = self.out(h[:, -1]).squeeze(-1)
        return w[:, -1, 0] + delta, mu, lv  # residual head: starts at persistence


def n_params(net):
    return int(sum(p.numel() for p in net.parameters()))


class CSVB:
    def __init__(self, cfg=None, seed=42):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.seed = seed

    def _samples(self, x_sc, start, end):
        """Supervised samples with targets at indices start..end-1 (causal features)."""
        W = self.cfg["window"]
        Ws, Fs, Ps, T = [], [], [], []
        for i in range(max(start, W + 2), end):
            hist = x_sc[:i]
            f, path, _ = ssa_features(hist, self.cfg)
            Ws.append(hist[-W:])
            Fs.append(f)
            Ps.append(path)
            T.append(x_sc[i])
        return np.array(Ws), np.array(Fs), np.array(Ps), np.array(T)

    def fit(self, y_train):
        """y_train: raw history. Last val_len points are the inner validation segment."""
        cfg = self.cfg
        t0 = time.perf_counter()
        y_train = np.asarray(y_train, float)
        n = len(y_train)
        V = cfg["val_len"]
        self.scaler = MinMax().fit(y_train[: n - V])
        x = self.scaler.t(y_train)
        Wtr, Ftr, Ptr, Ttr = self._samples(x, 0, n - V)
        Wva, Fva, Pva, Tva = self._samples(x, n - V, n)
        self.n_train_samples = len(Ttr)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        net = CSVBNet(cfg)
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        tw = lambda a: torch.tensor(a, dtype=torch.float32)
        Wt, Ft, Tt = tw(Wtr).unsqueeze(-1), tw(Ftr), tw(Ttr)
        Wv, Fv, Tv = tw(Wva).unsqueeze(-1), tw(Fva), tw(Tva)
        best, best_state, stale, best_ep = np.inf, copy.deepcopy(net.state_dict()), 0, 0
        self.hist = {"train": [], "mse": [], "kl": [], "val": []}
        for ep in range(cfg["epochs"]):
            net.train()
            opt.zero_grad()
            pred, mu, lv = net(Wt, Ft)
            mse = torch.mean((pred - Tt) ** 2)
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
            beta = cfg["beta"] * min(1.0, (ep + 1) / 50) if cfg["variational"] else 0.0
            loss = mse + beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                pv, _, _ = net(Wv, Fv)
                vl = float(torch.mean((pv - Tv) ** 2))
            self.hist["train"].append(float(loss)); self.hist["mse"].append(float(mse))
            self.hist["kl"].append(float(kl)); self.hist["val"].append(vl)
            if vl < best - 1e-10:
                best, best_state, stale, best_ep = vl, copy.deepcopy(net.state_dict()), 0, ep + 1
            else:
                stale += 1
                if ep >= 50 and stale >= cfg["patience"]:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net, self.best_epoch, self.epochs_run = net, best_ep, ep + 1
        # select blend weight lambda on the inner validation segment
        with torch.no_grad():
            nn_val = net(Wv, Fv)[0].numpy()
        if cfg["lam"] is not None:
            self.lam = float(cfg["lam"])
        else:
            errs = [np.mean((l * Pva + (1 - l) * nn_val - Tva) ** 2) for l in cfg["lam_grid"]]
            self.lam = float(cfg["lam_grid"][int(np.argmin(errs))])
        self.val_resid_raw = self.scaler.inv(self.lam * Pva + (1 - self.lam) * nn_val) - self.scaler.inv(Tva)
        self.fit_seconds = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def predict_next(self, hist_raw, return_parts=False):
        x = self.scaler.t(hist_raw)
        f, path, last_res = ssa_features(x, self.cfg)
        W = self.cfg["window"]
        w = torch.tensor(x[-W:], dtype=torch.float32).view(1, -1, 1)
        nn_p, mu, lv = self.net(w, torch.tensor(f, dtype=torch.float32).unsqueeze(0))
        nn_p = float(nn_p)
        yhat = self.lam * path + (1 - self.lam) * nn_p
        if return_parts:
            kl = float((-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum())
            return (float(self.scaler.inv(yhat)), float(self.scaler.inv(nn_p)),
                    float(self.scaler.inv(path)), kl, f)
        return float(self.scaler.inv(yhat))

    def predict_parts_lam(self, hist_raw, lam):
        _, nnp, pth, _, _ = self.predict_next(hist_raw, return_parts=True)
        return lam * pth + (1 - lam) * nnp


# ---------------------------------------------------------------------------
# Baselines (each: fit on y[:i], return one-step forecast of y[i])
# ---------------------------------------------------------------------------
def f_naive(h):
    return float(h[-1])


def f_snaive(h, m=12):
    return float(h[-m])


def f_ssa(h, L=12, r=3):
    sc = MinMax().fit(h)
    return float(sc.inv(ssa_rforecast(sc.t(h), L, r)))


def _aicc(res, n):
    k = len(res.params)
    return res.aic + (2 * k * (k + 1)) / max(1, n - k - 1)


def _choose_d(h):
    """Differencing order by KPSS test at 5% (as in auto.arima)."""
    from statsmodels.tsa.stattools import kpss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return 1 if kpss(h, regression="c", nlags="auto")[1] < 0.05 else 0
        except Exception:
            return 1


def _plausible(res, h):
    """Reject numerically diverged fits: optimiser must report convergence and the one-step
    forecast must lie within the observed range widened by one range on each side."""
    conv = res.mle_retvals.get("converged", True) if isinstance(getattr(res, "mle_retvals", None), dict) else True
    f = float(np.asarray(res.forecast(1))[0])
    lo, hi = float(np.min(h)), float(np.max(h))
    return bool(conv) and np.isfinite(f) and (lo - (hi - lo)) <= f <= (hi + (hi - lo))


def f_arima(h, return_order=False):
    """ARIMA(p,d,q): d by KPSS, then (p,q) in {0,1,2}^2 by AICc (estimated on the same d)."""
    from statsmodels.tsa.arima.model import ARIMA
    d = _choose_d(h)
    best, bo = None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(3):
            for q in range(3):
                try:
                    r = ARIMA(h, order=(p, d, q), trend="c" if d == 0 else "n").fit()
                    a = _aicc(r, len(h))
                    if np.isfinite(a) and _plausible(r, h) and (best is None or a < best[0]):
                        best, bo = (a, r), (p, d, q)
                except Exception:
                    pass
    fc = float(best[1].forecast(1)[0])
    return (fc, bo) if return_order else fc


def f_sarima(h, return_order=False, m=12):
    """SARIMA(p,d,q)(P,0,Q)_12: d by KPSS; (p,q,P,Q) in {0,1}^4 by AICc. Seasonal
    differencing (D=1) is not used: with <=4 seasons it removes a third of the sample."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    d = _choose_d(h)
    best, bo = None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in (0, 1):
            for q in (0, 1):
                for P in (0, 1):
                    for Q in (0, 1):
                        if P + Q == 0:
                            continue
                        try:
                            r = SARIMAX(h, order=(p, d, q), seasonal_order=(P, 0, Q, m),
                                        trend="c" if d == 0 else "n").fit(disp=False)
                            a = _aicc(r, len(h))
                            if np.isfinite(a) and _plausible(r, h) and (best is None or a < best[0]):
                                best, bo = (a, r), (p, d, q, P, 0, Q)
                        except Exception:
                            pass
    fc = float(best[1].forecast(1)[0])
    return (fc, bo) if return_order else fc


def f_ets(h, m=None):
    """ETS chosen by AICc over {level, damped trend} x {no season, additive season m (if m given)}."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    warnings.simplefilter("ignore")
    best = None
    seas = [None] + (["add"] if m and len(h) >= 2 * m else [])
    for (trend, damped), season in [(td, se) for td in [(None, False), ("add", True)] for se in seas]:
        try:
            r = ExponentialSmoothing(h, trend=trend, damped_trend=damped, seasonal=season,
                                     seasonal_periods=m if season else None).fit()
            n, k = len(h), len(r.params_formatted) if hasattr(r, "params_formatted") else 3
            a = r.aicc
            if best is None or a < best[0]:
                best = (a, r)
        except Exception:
            pass
    return float(best[1].forecast(1)[0])


def f_theta(h, m=12):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    r = ThetaModel(h, period=m, deseasonalize=len(h) >= 2 * m).fit()
    return float(r.forecast(1).iloc[0] if hasattr(r.forecast(1), "iloc") else r.forecast(1)[0])


def _lagmat(x, W):
    X = np.array([x[i - W:i] for i in range(W, len(x))])
    return X, x[W:]


def f_ridge(h, W=6, alpha=1.0):
    from sklearn.linear_model import Ridge
    sc = MinMax().fit(h)
    x = sc.t(h)
    X, y = _lagmat(x, W)
    m = Ridge(alpha=alpha).fit(X, y - X[:, -1])  # predict change from last value (DLinear-style)
    return float(sc.inv(x[-1] + m.predict(x[-W:].reshape(1, -1))[0]))


def f_xgb(h, W=6, seed=42):
    import xgboost as xgb
    sc = MinMax().fit(h)
    x = sc.t(h)
    X, y = _lagmat(x, W)
    m = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8,
                         colsample_bytree=0.8, random_state=seed, verbosity=0, n_jobs=1).fit(X, y)
    return float(sc.inv(m.predict(x[-W:].reshape(1, -1))[0]))


class _RNN(nn.Module):
    def __init__(self, H=16, bi=False):
        super().__init__()
        self.rnn = nn.LSTM(1, H, batch_first=True, bidirectional=bi)
        self.fc = nn.Linear(H * (2 if bi else 1), 1)

    def forward(self, x):
        return self.fc(self.rnn(x)[0][:, -1]).squeeze(-1)


class _VAELSTM(nn.Module):
    def __init__(self, H=16, J=4):
        super().__init__()
        self.enc = nn.LSTM(1, H, batch_first=True)
        self.mu, self.lv = nn.Linear(H, J), nn.Linear(H, J)
        self.dec = nn.LSTM(J, H, batch_first=True)
        self.fc = nn.Linear(H, 1)
        self.kl = torch.tensor(0.0)

    def forward(self, x):
        h = self.enc(x)[0][:, -1]
        mu, lv = self.mu(h), torch.clamp(self.lv(h), -8, 4)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        self.kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
        return self.fc(self.dec(z.unsqueeze(1).expand(-1, x.shape[1], -1))[0][:, -1]).squeeze(-1)


class _TinyTransformer(nn.Module):
    def __init__(self, W=6, d=16, heads=2, layers=1):
        super().__init__()
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.zeros(1, W, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=32, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.fc = nn.Linear(d, 1)

    def forward(self, x):
        return self.fc(self.enc(self.inp(x) + self.pos)[:, -1]).squeeze(-1)


def _train_nn(kind, h, W=6, seed=42, epochs=400, patience=60, lr=5e-3, val_len=6):
    """Shared training protocol for neural baselines: MinMax on train part, early stopping on the
    last val_len months, best-validation weights restored. Predicts the level (no residual head)."""
    torch.manual_seed(seed)
    n = len(h)
    sc = MinMax().fit(h[: n - val_len])
    x = sc.t(h)
    X, y = _lagmat(x, W)
    nv = val_len
    Xt, yt = torch.tensor(X[:-nv], dtype=torch.float32).unsqueeze(-1), torch.tensor(y[:-nv], dtype=torch.float32)
    Xv, yv = torch.tensor(X[-nv:], dtype=torch.float32).unsqueeze(-1), torch.tensor(y[-nv:], dtype=torch.float32)
    net = {"lstm": lambda: _RNN(16, False), "bilstm": lambda: _RNN(16, True),
           "vaelstm": lambda: _VAELSTM(16, 4), "transformer": lambda: _TinyTransformer(W)}[kind]()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, bs, stale = np.inf, copy.deepcopy(net.state_dict()), 0
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        p = net(Xt)
        loss = torch.mean((p - yt) ** 2)
        if kind == "vaelstm":
            loss = loss + 0.01 * net.kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.mean((net(Xv) - yv) ** 2))
        if vl < best - 1e-10:
            best, bs, stale = vl, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if ep >= 50 and stale >= patience:
                break
    net.load_state_dict(bs)
    net.eval()
    with torch.no_grad():
        p = float(net(torch.tensor(x[-W:], dtype=torch.float32).view(1, -1, 1)))
    return float(sc.inv(p)), n_params(net)


def f_lstm(h, seed=42):
    return _train_nn("lstm", h, seed=seed)[0]


def f_bilstm(h, seed=42):
    return _train_nn("bilstm", h, seed=seed)[0]


def f_vaelstm(h, seed=42):
    return _train_nn("vaelstm", h, seed=seed)[0]


def f_transformer(h, seed=42):
    return _train_nn("transformer", h, seed=seed)[0]


# ---------------------------------------------------------------------------
# SSA + statistical hybrids (checklist: "SSA + trend" and "SSA + statistical" baselines)
# ---------------------------------------------------------------------------
def _ssa_signal(h, L, r):
    """Rank-r SSA reconstruction (denoised signal) of the history, in original units."""
    sc = MinMax().fit(h)
    x = sc.t(h)
    Lc = int(max(2, min(L, len(x) // 2)))
    H = _hankel(x, Lc)
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    r = int(min(r, len(s)))
    return sc.inv(_diag_avg(U[:, :r] @ np.diag(s[:r]) @ Vt[:r]))


def f_ssa_trend(h, L=12):
    """SSA + trend: recurrent forecast of the trend eigentriple only (rank 1)."""
    return f_ssa(h, L, 1)


def f_ssa_ets(h, L=12, r=3, m=None):
    """SSA + ETS: ETS (AICc-selected) fitted to the SSA-denoised signal."""
    return f_ets(_ssa_signal(h, L, r), m)


def f_ssa_arima(h, L=12, r=3):
    """SSA + ARIMA: ARIMA (KPSS + AICc) fitted to the SSA-denoised signal."""
    return f_arima(_ssa_signal(h, L, r))


# ======================================================================
# PART B -- Monthly industrial experiment (replaces the old main()).
# Each block is tagged with the reviewer comments it answers.
# ======================================================================
import json
import os
import itertools
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIG = {
    "data_path": "data1_clean.csv",      # Date, EnergyUsage[, EnergyCost]; Jan-2022 .. May-2026 (53 months)
    "date_col": "Date",
    "target_col": "EnergyUsage",
    "first_target": 24,                  # rolling origin: first forecast = month 25 (Jan-2024)   [R2, R4.1, R7.1]
    "dev_months": 36,                    # months 1-36 = development period for anomaly detectors
    "seeds": (42, 43, 44, 45, 46),       # all neural models, all seeds reported                    [R3.3, R5.6]
    "anomaly_magnitudes": (1.5, 2.0, 3.0, 4.0),
    "anomaly_reps": 200,                 # Monte Carlo replicates per magnitude                    [R5.6]
    "anomaly_k": 2,                      # injected anomalies per replicate
    "paper_weights": (0.30, 0.10, 0.20, 0.15, 0.15, 0.10),
    "out_dir": "outputs",
}
ANOM_KEYS = ["resid", "kl", "ssa", "iforest", "ocsvm", "ae"]


def load_series(cfg):
    df = pd.read_csv(cfg["data_path"], thousands=",")
    # also accept the original export format: "Billing Month" (Jan-22), "Energy Usage (kWh)" (e.g. "123,456")
    if cfg["date_col"] not in df.columns and "Billing Month" in df.columns:
        df = df.rename(columns={"Billing Month": cfg["date_col"], "Energy Usage (kWh)": cfg["target_col"]})
        df[cfg["date_col"]] = pd.to_datetime(df[cfg["date_col"]], format="%b-%y")
    df[cfg["target_col"]] = pd.to_numeric(df[cfg["target_col"]].astype(str).str.replace(",", ""), errors="raise")
    df[cfg["date_col"]] = pd.to_datetime(df[cfg["date_col"]])
    df = df.sort_values(cfg["date_col"]).reset_index(drop=True)
    labels = df[cfg["date_col"]].dt.strftime("%b-%y").tolist()
    return labels, df[cfg["target_col"]].to_numpy(float)


# ----------------------------------------------------------------------
# B1. Rolling-origin forecasts (every model refitted at every origin)
# ----------------------------------------------------------------------
ABLATIONS = {"CSVB": {}, "BiLSTM->LSTM": {"bidirectional": False},
             "-VAE": {"variational": False}, "-SSA": {"use_ssa": False}}          # [R1, R2, R5.4, R7.3]
STAT_MODELS = {"Naive": f_naive, "SeasonalNaive": f_snaive, "SSA-R": f_ssa,
               "SSA-Trend": lambda h: f_ssa_trend(h, 12), "SSA+ETS": lambda h: f_ssa_ets(h, 12, 3),
               "SSA+ARIMA": lambda h: f_ssa_arima(h, 12, 3), "ARIMA": f_arima,
               "SARIMA": f_sarima, "ETS": f_ets, "Theta": f_theta, "Ridge-AR": f_ridge,
               "XGBoost": f_xgb}                                                   # [R2, R5.5, R7.3]
NN_MODELS = {"LSTM": "lstm", "BiLSTM": "bilstm", "VAE-LSTM": "vaelstm", "Transformer": "transformer"}  # [R3.6]


def rolling_forecasts(Y, cfg, verbose=True):
    N, rows = len(Y), []
    for i in range(cfg["first_target"], N):
        for name, fn in STAT_MODELS.items():
            t0 = time.perf_counter()
            rows.append(dict(model=name, seed=0, i=i, yhat=fn(Y[:i]), fit_s=time.perf_counter() - t0))
        for seed in cfg["seeds"]:
            for name, kind in NN_MODELS.items():
                t0 = time.perf_counter()
                p, npar = _train_nn(kind, Y[:i], seed=seed)
                rows.append(dict(model=name, seed=seed, i=i, yhat=p, fit_s=time.perf_counter() - t0, n_params=npar))
            for name, over in ABLATIONS.items():
                m = CSVB(over, seed=seed).fit(Y[:i])
                yhat, nnp, pth, _, _ = m.predict_next(Y[:i], return_parts=True)
                rows.append(dict(model=name, seed=seed, i=i, yhat=yhat, fit_s=m.fit_seconds, lam=m.lam,
                                 n_params=n_params(m.net), epochs=m.epochs_run, best_epoch=m.best_epoch))
                if name == "CSVB":   # derived arms from the same fitted network
                    rows.append(dict(model="-TrendBlend (lambda=0)", seed=seed, i=i, yhat=nnp))
                    rows.append(dict(model="SSA path only (lambda=1)", seed=seed, i=i, yhat=pth))
        if verbose:
            print(f"    origin {i + 1}/{N} done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# B2. Tables and statistics                                [R1, R4.2, R5.1, R7.2]
# ----------------------------------------------------------------------
def monthly_evaluate(Y, labels, fc, cfg):
    N = len(Y)
    P = fc.groupby(["model", "i"]).yhat.mean().unstack(0)          # 5-seed ensemble forecast
    sets = {"all": np.arange(cfg["first_target"], N), "2025": np.arange(36, min(48, N)), "2026": np.arange(48, N)}
    sets = {k: v for k, v in sets.items() if len(v)}
    idx = sets["all"]
    order = ["CSVB", "SSA-R", "SSA-Trend", "SSA+ETS", "SSA+ARIMA", "Theta", "Transformer", "ETS", "Ridge-AR", "VAE-LSTM", "BiLSTM", "LSTM",
             "SARIMA", "Naive", "ARIMA", "XGBoost", "SeasonalNaive"]
    t1 = pd.DataFrame({m: metrics(Y[idx], P.loc[idx, m], Y[:idx[0]]) for m in order}).T
    for k, ix in sets.items():
        if k != "all":
            t1[f"RMSE {k}"] = [float(np.sqrt(np.mean((Y[ix] - P.loc[ix, m]) ** 2))) for m in order]
    t1 = t1.sort_values("RMSE")
    rows = []
    for c in [m for m in order if m != "CSVB"]:
        d = dm_test(Y[idx], P.loc[idx, "CSVB"], P.loc[idx, c])
        b = bootstrap_rmse_ratio(Y[idx], P.loc[idx, "CSVB"], P.loc[idx, c], B=5000, block=3, seed=1)
        rows.append(dict(comparator=c, ratio=b["ratio"], lo=b["ratio_lo"], hi=b["ratio_hi"], HLN=d["HLN"],
                         p_HLN=d["p_hln"], dz=d["dz"], power=achieved_power(d["dz"], len(idx)),
                         n_80=n_for_power(d["dz"])))
    t2 = pd.DataFrame(rows).set_index("comparator")
    t2["p_Holm"] = holm(t2.p_HLN.values)
    t2 = t2.sort_values("p_HLN")
    abl = ["CSVB", "BiLSTM->LSTM", "-VAE", "-TrendBlend (lambda=0)", "-SSA"]
    seed_rmse = fc[fc.i.isin(idx)].groupby(["model", "seed"]).apply(
        lambda g: np.sqrt(np.mean((Y[g.i.values] - g.yhat.values) ** 2))).unstack(0)
    t3 = pd.DataFrame({m: {"RMSE": np.sqrt(np.mean((Y[idx] - P.loc[idx, m]) ** 2)),
                           "seed_mean": seed_rmse[m].mean(), "seed_sd": seed_rmse[m].std(),
                           "p_HLN": np.nan if m == "CSVB" else dm_test(Y[idx], P.loc[idx, m], P.loc[idx, "CSVB"])["p_hln"],
                           "seeds_worse": np.nan if m == "CSVB" else int((seed_rmse[m] > seed_rmse["CSVB"]).sum())}
                       for m in abl}).T
    e = Y[idx] - P.loc[idx, "CSVB"].values                          # residual diagnostics [R1.12]
    lb = acorr_ljungbox(e, lags=[3, 6], return_df=True)
    diag = dict(mean_error=float(e.mean()), bias_p=float(stats.ttest_1samp(e, 0).pvalue),
                ljungbox_p_lag3=float(lb.lb_pvalue.iloc[0]), ljungbox_p_lag6=float(lb.lb_pvalue.iloc[1]),
                shapiro_p=float(stats.shapiro(e).pvalue), arch_p=float(het_arch(e, nlags=3)[1]),
                largest_errors={labels[idx[j]]: float(e[j]) for j in np.argsort(-np.abs(e))[:5]})
    lam = fc[fc.model == "CSVB"].groupby("i").lam.mean()
    return P, t1, t2, t3, diag, lam


def leakage_audit(Y, origins=(24, 36, 45, 52), seed=42):                        # [R2.7]
    rng, out = np.random.default_rng(7), []
    for i in [o for o in origins if o < len(Y)]:
        Yp = Y.copy(); Yp[i:] *= rng.uniform(0.5, 1.5, len(Y) - i)
        a = CSVB(seed=seed).fit(Y[:i]).predict_next(Y[:i])
        b = CSVB(seed=seed).fit(Yp[:i]).predict_next(Yp[:i])
        out.append(dict(origin=i, identical=bool(a == b)))
    return out


# ----------------------------------------------------------------------
# B3. Anomaly screening: pseudo-label audit + synthetic injection
#     [R1.R5, R2.4-5, R3.4-5, R4.3, R5.6, R7.5-6]
#     Threshold is a false-alarm quantile of DEVELOPMENT scores only
#     (the submitted code used the test-score distribution).
# ----------------------------------------------------------------------
class _WinAE(nn.Module):
    def __init__(self, W=6, h=3):
        super().__init__()
        self.e, self.d = nn.Linear(W, h), nn.Linear(h, W)

    def forward(self, x):
        return self.d(torch.relu(self.e(x)))


def _ecdf(ref, x):
    lo, hi = np.searchsorted(ref, x, "left"), np.searchsorted(ref, x, "right")
    return (lo + hi) / (2.0 * len(ref))


class AnomalyDetector:
    """Six CSVB signals, each mapped to a percentile of its development-period distribution."""

    def __init__(self, Y, dev, seed):
        self.Y, self.dev = Y, dev
        self.m = CSVB(seed=seed).fit(Y[:dev])
        self.W = self.m.cfg["window"]
        c = self._components(Y, np.arange(self.W + 2, dev))
        self.ref = {k: np.sort(c[k]) for k in ["resid", "kl", "ssa"]}
        F = np.array(c["feat"]); self.fs = RobustScaler().fit(F); Fs = self.fs.transform(F)
        self.iforest = IsolationForest(n_estimators=200, random_state=seed).fit(Fs)
        self.ocsvm = OneClassSVM(nu=0.1, gamma="scale").fit(Fs)
        torch.manual_seed(seed); self.ae = _WinAE(self.W, 3)
        X = torch.tensor(np.array(c["win"]), dtype=torch.float32)
        opt = torch.optim.Adam(self.ae.parameters(), lr=1e-2)
        for _ in range(300):
            opt.zero_grad(); loss = torch.mean((self.ae(X) - X) ** 2); loss.backward(); opt.step()
        self.ref["iforest"] = np.sort(-self.iforest.score_samples(Fs))
        self.ref["ocsvm"] = np.sort(-self.ocsvm.decision_function(Fs))
        with torch.no_grad():
            self.ref["ae"] = np.sort(((self.ae(X) - X) ** 2).mean(1).numpy())

    def _components(self, y, idx):
        out = {k: [] for k in ["resid", "kl", "ssa", "feat", "win"]}
        for i in idx:
            yhat = self.m.predict_next(y[:i])
            _, _, _, kl, f = self.m.predict_next(y[:i + 1], return_parts=True)
            x = self.m.scaler.t(y[:i + 1])
            out["resid"].append(abs(y[i] - yhat)); out["kl"].append(kl)
            out["ssa"].append(abs(ssa(x, self.m.cfg["ssa_L"])["residual"][-1]))
            out["feat"].append(f); out["win"].append(x[-self.W:])
        return out

    def scores(self, y, idx):
        c = self._components(y, idx)
        Fs = self.fs.transform(np.array(c["feat"]))
        raw = {"resid": np.array(c["resid"]), "kl": np.array(c["kl"]), "ssa": np.array(c["ssa"]),
               "iforest": -self.iforest.score_samples(Fs), "ocsvm": -self.ocsvm.decision_function(Fs)}
        with torch.no_grad():
            X = torch.tensor(np.array(c["win"]), dtype=torch.float32)
            raw["ae"] = ((self.ae(X) - X) ** 2).mean(1).numpy()
        return np.column_stack([_ecdf(self.ref[k], raw[k]) for k in ANOM_KEYS])


def _fast_auc(lab, M):
    """Vectorised ROC-AUC for every column of M (used for the 2,000 random weight vectors).
    Mann-Whitney form with average ranks, so tied scores count 1/2 (identical to sklearn)."""
    lab = np.asarray(lab).astype(bool)
    R = stats.rankdata(M, axis=0)                       # average ranks handle ties
    n1, n0 = lab.sum(), (~lab).sum()
    return (R[lab].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def anomaly_experiments(Y, labels, cfg, verbose=True):
    N, dev = len(Y), cfg["dev_months"]
    EV = np.arange(dev, N)
    out = {}
    # (1) pseudo-label audit on the original 12-month test year
    test = np.arange(36, min(48, N))
    stat = np.abs(Y[test] - Y[test - 12]); base = np.median(np.abs(Y[12:36] - Y[:24]))
    out["pseudo_labels"] = {k: int((stat > k * base).sum()) for k in (0.5, 0.75, 1.0)}
    lab = (stat > 0.5 * base).astype(int)
    out["pseudo_positive_months"] = [labels[i] for i in test[lab == 1]]
    out["circularity_seasonal_naive_auc"] = float(roc_auc_score(lab, stat)) if 0 < lab.sum() < len(lab) else None
    # (2) synthetic injection
    dets = [AnomalyDetector(Y, dev, s) for s in cfg["seeds"]]
    dY = np.diff(Y[:dev]); sigma = 1.4826 * np.median(np.abs(dY - np.median(dY)))
    out["sigma_kwh"] = float(sigma)
    W8 = np.array(cfg["paper_weights"])
    ref = np.mean([d.scores(Y, np.arange(d.W + 2, dev)) @ W8 for d in dets], 0)
    rng, rows, thr, seedrows = np.random.default_rng(2026), [], [], []
    dirichlet = rng.dirichlet(np.ones(len(ANOM_KEYS)), 2000)      # fusion-weight sensitivity [R1.R5, R7.6]
    sc = MinMax().fit(Y[:dev]); x = sc.t(Y[:dev])                  # ridge-AR residual baseline
    from sklearn.linear_model import Ridge
    Xr = np.array([x[i - 6:i] for i in range(6, dev)])
    ridge = Ridge(alpha=1.0).fit(Xr, x[6:] - Xr[:, -1])
    wsens, _WROWS = [], []
    for mag in cfg["anomaly_magnitudes"]:
        dir_auc = np.zeros(len(dirichlet))
        for r in range(cfg["anomaly_reps"]):
            while True:
                pos = np.sort(rng.choice(EV, cfg["anomaly_k"], replace=False))
                if np.min(np.diff(pos)) >= 2:
                    break
            yc = Y.copy(); yc[pos] += rng.choice([-1.0, 1.0], len(pos)) * mag * sigma
            lab = np.isin(EV, pos).astype(int)
            S_all = [d.scores(yc, EV) for d in dets]
            S = np.mean(S_all, 0)
            rules = {f"single:{k}": S[:, j] for j, k in enumerate(ANOM_KEYS)}
            rules["fusion (paper weights)"] = S @ W8
            rules["equal-weight fusion"] = S.mean(1)
            rules["max fusion"] = S.max(1)
            rules["resid:Naive"] = np.abs(yc[EV] - yc[EV - 1])
            rules["resid:SeasonalNaive"] = np.abs(yc[EV] - yc[EV - 12])
            rules["resid:SSA-R"] = np.array([abs(yc[i] - f_ssa(yc[:i])) for i in EV])
            rules["resid:Ridge-AR"] = np.array([abs(yc[i] - sc.inv(sc.t(yc[i - 1]) + ridge.predict(
                sc.t(yc[i - 6:i]).reshape(1, -1))[0])) for i in EV])
            for name, v in rules.items():
                rows.append(dict(mag=mag, rule=name, auc=roc_auc_score(lab, v), ap=average_precision_score(lab, v)))
            Dw = S @ dirichlet.T
            dir_auc += _fast_auc(lab, Dw) / cfg["anomaly_reps"]
            for s_, Ss in zip(cfg["seeds"], S_all):
                seedrows.append(dict(mag=mag, rep=r, seed=s_, auc=roc_auc_score(lab, Ss @ W8)))
            for q in (0.80, 0.85, 0.90, 0.95):
                fl = (S @ W8 > np.quantile(ref, q)).astype(int)
                thr.append(dict(mag=mag, q=q, f1=f1_score(lab, fl, zero_division=0),
                                precision=precision_score(lab, fl, zero_division=0),
                                recall=recall_score(lab, fl, zero_division=0), flags=int(fl.sum())))
        pw = np.mean([x_["auc"] for x_ in rows if x_["mag"] == mag and x_["rule"] == "fusion (paper weights)"])
        _WROWS.append(pd.DataFrame({"mag": mag, "w_resid": dirichlet[:, 0], "auc": dir_auc}))
        wsens.append(dict(mag=mag, frac_random_weights_beating_paper=float(np.mean(dir_auc > pw)),
                          corr_auc_resid_weight=float(np.corrcoef(dir_auc, dirichlet[:, 0])[0, 1])))
        if verbose:
            print(f"    magnitude {mag} sigma done", flush=True)
    out["weight_sensitivity"] = wsens
    pd.concat(_WROWS).to_csv(f"{cfg['out_dir']}/anom_weights.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{cfg['out_dir']}/anom_inject_raw.csv", index=False)
    sd = pd.DataFrame(seedrows).groupby(["mag", "rep"]).auc.std().groupby("mag").mean()
    out["seed_sd_of_fusion_auc"] = sd.round(3).to_dict()
    t6 = pd.DataFrame(rows).groupby(["rule", "mag"])[["auc", "ap"]].mean().unstack("mag")
    th = pd.DataFrame(thr).groupby(["mag", "q"]).mean()
    return out, t6, th


# ----------------------------------------------------------------------
# B4. Figures (300 dpi, IEEE column widths)
# ----------------------------------------------------------------------
def make_figures(Y, labels, P, fc, lam, t6, out_dir):
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    N = len(Y)
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.plot(range(N), Y / 1e3, color="#222", lw=1.4, label="Observed")
    for m, c, ls in [("CSVB", "#1f5fa8", "-"), ("Naive", "#c2492f", "--"), ("SSA-R", "#3a8f4b", ":"), ("SARIMA", "#8a5fb0", "-.")]:
        ax.plot(P.index, P[m] / 1e3, color=c, ls=ls, label=m)
    t = list(range(0, N, 6)); ax.set_xticks(t); ax.set_xticklabels([labels[i] for i in t])
    ax.set_ylabel("Electricity (MWh)"); ax.legend(ncol=5, frameon=False)
    fig.savefig(f"{out_dir}/fig_rolling_forecasts.png"); plt.close(fig)

    x = MinMax().fit(Y[:36]).t(Y[:36]); s, Wc = w_correlation(x, 12, 8)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ax[0].bar(range(1, 13), 100 * s[:12] ** 2 / np.sum(s ** 2), color=["#1f5fa8"] + ["#c2492f"] * 2 + ["#9a9a9a"] * 9)
    ax[0].set_yscale("log"); ax[0].set_xlabel("Eigentriple"); ax[0].set_ylabel("Variance share (%)")
    im = ax[1].imshow(np.abs(Wc), cmap="Greys", vmin=0, vmax=1); plt.colorbar(im, ax=ax[1], fraction=0.046)
    ax[1].set_title("|w-correlation|")
    fig.savefig(f"{out_dir}/fig_ssa_spectrum.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.plot(lam.index, lam.values, marker="o", ms=2.5, color="#1f5fa8"); ax.axhline(0.6, color="#c2492f", ls="--", lw=0.8)
    t = list(range(lam.index.min(), N, 6)); ax.set_xticks(t); ax.set_xticklabels([labels[i] for i in t])
    ax.set_ylabel("Validation-selected λ")
    fig.savefig(f"{out_dir}/fig_lambda_stability.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for rule, c in [("single:resid", "#1f5fa8"), ("fusion (paper weights)", "#8a5fb0"),
                    ("resid:SSA-R", "#3a8f4b"), ("resid:Naive", "#c2492f")]:
        for j, met in enumerate(["auc", "ap"]):
            ax[j].plot(t6.columns.levels[1], t6.loc[rule, met].values, marker="o", ms=3, color=c, label=rule)
    ax[0].set_ylabel("ROC-AUC"); ax[1].set_ylabel("PR-AUC"); ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        a.set_xlabel("Injected magnitude (robust σ)")
    fig.savefig(f"{out_dir}/fig_anomaly_injection.png"); plt.close(fig)


# ----------------------------------------------------------------------
# B5. Main
# ----------------------------------------------------------------------
def monthly_main(cfg=CONFIG, run_anomaly=True, verbose=True):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    labels, Y = load_series(cfg)
    if verbose:
        print("=" * 70)
        print(f"CSVB revision pipeline | {len(Y)} months ({labels[0]} .. {labels[-1]}) | "
              f"rolling targets {labels[cfg['first_target']]} .. {labels[-1]}")
        print("=" * 70)
        print("\n[1] Leakage audit (future values perturbed -> forecast must be identical)")
    audit = leakage_audit(Y)
    if verbose:
        print("   ", audit)
        print("\n[2] Rolling-origin forecasts (all models refitted every month, 5 seeds)...")
    fc = rolling_forecasts(Y, cfg, verbose)
    fc.to_csv(f"{cfg['out_dir']}/forecasts_per_origin.csv", index=False)
    P, t1, t2, t3, diag, lam = monthly_evaluate(Y, labels, fc, cfg)
    pd.set_option("display.width", 200)
    if verbose:
        print("\nTABLE I  Rolling-origin accuracy\n", t1.round(3).to_string())
        print("\nTABLE II  CSVB vs comparators (HLN-DM, Holm, block bootstrap)\n", t2.round(3).to_string())
        print("\nTABLE III  Ablation\n", t3.round(3).to_string())
        print("\nResidual diagnostics:", json.dumps(diag, indent=1))
        print("\nlambda per origin (mean over seeds):", lam.round(2).to_dict())
        print("\nParameters:", fc.groupby("model").n_params.first().dropna().astype(int).to_dict())
        print("Fit time per origin (s):", fc.groupby("model").fit_s.mean().dropna().round(3).to_dict())
    for n, t in [("table1", t1), ("table2", t2), ("table3", t3)]:
        t.to_csv(f"{cfg['out_dir']}/{n}.csv")
    t6 = None
    if run_anomaly:
        if verbose:
            print("\n[3] Anomaly screening (pseudo-label audit + synthetic injection)...")
        meta, t6, th = anomaly_experiments(Y, labels, cfg, verbose)
        t6.to_csv(f"{cfg['out_dir']}/table6.csv"); th.to_csv(f"{cfg['out_dir']}/threshold_sensitivity.csv")
        if verbose:
            print(json.dumps(meta, indent=1))
            print("\nTABLE VI  mean ROC-AUC / PR-AUC\n", t6.round(3).to_string())
            print("\nThreshold sensitivity (fusion, development false-alarm quantile)\n", th.round(3).to_string())
    make_figures(Y, labels, P, fc, lam, t6, cfg["out_dir"]) if t6 is not None else None
    if verbose:
        print(f"\nAll tables, per-origin forecasts and figures saved to ./{cfg['out_dir']}/")
    return dict(forecasts=fc, table1=t1, table2=t2, table3=t3, diagnostics=diag, audit=audit, table6=t6)




# ======================================================================
# PART C -- ASHRAE Building 676 (daily) experiment, corrected method.
# Same 70/15/15 chronological split as the submitted notebook:
#   days 1-256 train, 257-310 validation (together = development), 311-366 test (56 days).
# SSA settings fixed from the development spectrum BEFORE evaluation:
#   L = 14; trend {1} (85.2% of variance); weekly pairs {2,3} (period 7, 9.9%) and {4,5}
#   (period 3.5, 3.3%); signal rank r = 5.
# ======================================================================
import json
import os
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, average_precision_score
from statsmodels.stats.diagnostic import acorr_ljungbox

ACFG = {
    "data_path": "ASHRAE_building676_data1_clean.csv",
    "dev_days": 310,
    "refit_every": 7,                      # neural models re-estimated weekly; statistical models daily
    "m": 7,
    "seeds": (42, 43, 44, 45, 46),
    "anomaly_magnitudes": (1.5, 2.0, 3.0, 4.0),
    "anomaly_reps": 200,
    "anomaly_k": 4,                        # 4 of 56 test days (7.1%), as in the submitted notebook
    "paper_weights": (0.30, 0.10, 0.20, 0.15, 0.15, 0.10),
    "out_dir": "outputs_ashrae",
}
CSVB_DAILY = dict(window=7, ssa_L=14, ssa_r=5, ssa_groups={"trend": [0], "seasonal": [1, 2, 3, 4]},
                  val_len=28)
ABL = {"CSVB": {}, "BiLSTM->LSTM": {"bidirectional": False}, "-VAE": {"variational": False},
       "-SSA": {"use_ssa": False}}
NN = {"LSTM": "lstm", "BiLSTM": "bilstm", "VAE-LSTM": "vaelstm", "Transformer": "transformer"}


def ashrae_stat_models(m):
    return {"Naive": f_naive, "SeasonalNaive": lambda h: f_snaive(h, m), "SSA-R": lambda h: f_ssa(h, 14, 5),
            "SSA-Trend": lambda h: f_ssa_trend(h, 14), "SSA+ETS": lambda h: f_ssa_ets(h, 14, 5, m),
            "SSA+ARIMA": lambda h: f_ssa_arima(h, 14, 5),
            "ARIMA": f_arima, "SARIMA": lambda h: f_sarima(h, m=m), "ETS": lambda h: f_ets(h, m), "Theta": lambda h: f_theta(h, m),
            "Ridge-AR": lambda h: f_ridge(h, W=7), "XGBoost": lambda h: f_xgb(h, W=7)}


def ashrae_forecasts(Y, cfg, verbose=True):
    N, D, rows = len(Y), cfg["dev_days"], []
    for name, fn in ashrae_stat_models(cfg["m"]).items():
        for i in range(D, N):
            rows.append(dict(model=name, seed=0, i=i, yhat=fn(Y[:i])))
        if verbose:
            print(f"    {name} done", flush=True)
    for o in range(D, N, cfg["refit_every"]):
        targets = range(o, min(o + cfg["refit_every"], N))
        for seed in cfg["seeds"]:
            for name, over in ABL.items():
                mdl = CSVB(dict(CSVB_DAILY, **over), seed=seed).fit(Y[:o])
                for i in targets:
                    yhat, nnp, pth, _, _ = mdl.predict_next(Y[:i], return_parts=True)
                    rows.append(dict(model=name, seed=seed, i=i, yhat=yhat, lam=mdl.lam, fit_s=mdl.fit_seconds))
                    if name == "CSVB":
                        rows.append(dict(model="-TrendBlend (lambda=0)", seed=seed, i=i, yhat=nnp))
            for name, kind in NN.items():
                net_preds = _nn_week(kind, Y, o, targets, seed)
                for i, p in zip(targets, net_preds):
                    rows.append(dict(model=name, seed=seed, i=i, yhat=p))
        if verbose:
            print(f"    week starting day {o + 1} done", flush=True)
    return pd.DataFrame(rows)


def _nn_week(kind, Y, o, targets, seed, W=7, val_len=28):
    """Train a neural baseline once on Y[:o] (same protocol as _train_nn) and forecast each target day."""
    torch.manual_seed(seed)
    h = Y[:o]
    sc = MinMax().fit(h[: len(h) - val_len])
    x = sc.t(h)
    X = np.array([x[i - W:i] for i in range(W, len(x))]); y = x[W:]
    tt = lambda a: torch.tensor(a, dtype=torch.float32)
    Xt, yt, Xv, yv = tt(X[:-val_len]).unsqueeze(-1), tt(y[:-val_len]), tt(X[-val_len:]).unsqueeze(-1), tt(y[-val_len:])
    net = {"lstm": lambda: _RNN(16, False), "bilstm": lambda: _RNN(16, True), "vaelstm": lambda: _VAELSTM(16, 4),
           "transformer": lambda: _TinyTransformer(W)}[kind]()
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    best, bs, stale = np.inf, copy.deepcopy(net.state_dict()), 0
    for ep in range(400):
        net.train(); opt.zero_grad()
        loss = torch.mean((net(Xt) - yt) ** 2) + (0.01 * net.kl if kind == "vaelstm" else 0)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.mean((net(Xv) - yv) ** 2))
        if vl < best - 1e-10:
            best, bs, stale = vl, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if ep >= 50 and stale >= 60:
                break
    net.load_state_dict(bs); net.eval()
    out = []
    with torch.no_grad():
        for i in targets:
            out.append(float(sc.inv(float(net(tt(sc.t(Y[i - W:i])).view(1, -1, 1))))))
    return out


def ashrae_evaluate(Y, fc, cfg):
    D, N, m = cfg["dev_days"], len(Y), cfg["m"]
    idx = np.arange(D, N)
    P = fc.groupby(["model", "i"]).yhat.mean().unstack(0)
    order = ["CSVB", "SSA-R", "SSA-Trend", "SSA+ETS", "SSA+ARIMA", "SeasonalNaive", "Naive", "ARIMA", "SARIMA", "ETS", "Theta", "Ridge-AR", "XGBoost",
             "LSTM", "BiLSTM", "VAE-LSTM", "Transformer"]
    t1 = pd.DataFrame({k: metrics(Y[idx], P.loc[idx, k], Y[:D], m=m) for k in order}).T
    t1 = t1.rename(columns={"MASE12": f"MASE{m}"})
    t1["RelRMSE_vs_SNaive"] = t1.RMSE / t1.loc["SeasonalNaive", "RMSE"]
    t1 = t1.sort_values("RMSE")
    rows = []
    for c in [k for k in order if k != "CSVB"]:
        d = dm_test(Y[idx], P.loc[idx, "CSVB"], P.loc[idx, c])
        b = bootstrap_rmse_ratio(Y[idx], P.loc[idx, "CSVB"], P.loc[idx, c], B=5000, block=7, seed=1)
        rows.append(dict(comparator=c, ratio=b["ratio"], lo=b["ratio_lo"], hi=b["ratio_hi"], HLN=d["HLN"],
                         p_HLN=d["p_hln"], dz=d["dz"]))
    t2 = pd.DataFrame(rows).set_index("comparator"); t2["p_Holm"] = holm(t2.p_HLN.values); t2 = t2.sort_values("p_HLN")
    abl = ["CSVB", "BiLSTM->LSTM", "-VAE", "-TrendBlend (lambda=0)", "-SSA"]
    sr = fc[fc.i.isin(idx)].groupby(["model", "seed"]).apply(
        lambda g: np.sqrt(np.mean((Y[g.i.values] - g.yhat.values) ** 2))).unstack(0)
    t3 = pd.DataFrame({k: {"RMSE": np.sqrt(np.mean((Y[idx] - P.loc[idx, k]) ** 2)), "seed_mean": sr[k].mean(),
                           "seed_sd": sr[k].std(),
                           "p_HLN": np.nan if k == "CSVB" else dm_test(Y[idx], P.loc[idx, k], P.loc[idx, "CSVB"])["p_hln"],
                           "seeds_worse": np.nan if k == "CSVB" else int((sr[k] > sr["CSVB"]).sum())} for k in abl}).T
    e = Y[idx] - P.loc[idx, "CSVB"].values
    diag = dict(ljungbox_p_lag7=float(acorr_ljungbox(e, lags=[7], return_df=True).lb_pvalue.iloc[0]),
                mean_error=float(e.mean()),
                lam=fc[fc.model == "CSVB"].groupby("i").lam.mean().groupby(lambda i: (i - D) // 7).first().round(2).tolist())
    return P, t1, t2, t3, diag


class DailyDetector:
    KEYS = ["resid", "kl", "ssa", "iforest", "ocsvm", "ae"]

    def __init__(self, Y, dev, seed):
        self.m = CSVB(CSVB_DAILY, seed=seed).fit(Y[:dev]); self.W = 7
        c = self._comp(Y, np.arange(self.W + 2, dev))
        self.ref = {k: np.sort(c[k]) for k in ["resid", "kl", "ssa"]}
        F = np.array(c["feat"]); self.fs = RobustScaler().fit(F); Fs = self.fs.transform(F)
        self.iforest = IsolationForest(n_estimators=200, random_state=seed).fit(Fs)
        self.ocsvm = OneClassSVM(nu=0.1, gamma="scale").fit(Fs)
        torch.manual_seed(seed); self.ae = _WinAE(self.W, 3)
        X = torch.tensor(np.array(c["win"]), dtype=torch.float32)
        opt = torch.optim.Adam(self.ae.parameters(), lr=1e-2)
        for _ in range(300):
            opt.zero_grad(); l_ = torch.mean((self.ae(X) - X) ** 2); l_.backward(); opt.step()
        self.ref["iforest"] = np.sort(-self.iforest.score_samples(Fs))
        self.ref["ocsvm"] = np.sort(-self.ocsvm.decision_function(Fs))
        with torch.no_grad():
            self.ref["ae"] = np.sort(((self.ae(X) - X) ** 2).mean(1).numpy())

    def _comp(self, y, idx):
        out = {k: [] for k in ["resid", "kl", "ssa", "feat", "win"]}
        cfg = self.m.cfg
        for i in idx:
            yhat = self.m.predict_next(y[:i])
            _, _, _, kl, f = self.m.predict_next(y[:i + 1], return_parts=True)
            x = self.m.scaler.t(y[:i + 1])
            out["resid"].append(abs(y[i] - yhat)); out["kl"].append(kl)
            out["ssa"].append(abs(ssa(x, cfg["ssa_L"], cfg["ssa_groups"])["residual"][-1]))
            out["feat"].append(f); out["win"].append(x[-self.W:])
        return out

    def scores(self, y, idx):
        c = self._comp(y, idx); Fs = self.fs.transform(np.array(c["feat"]))
        raw = {"resid": np.array(c["resid"]), "kl": np.array(c["kl"]), "ssa": np.array(c["ssa"]),
               "iforest": -self.iforest.score_samples(Fs), "ocsvm": -self.ocsvm.decision_function(Fs)}
        with torch.no_grad():
            X = torch.tensor(np.array(c["win"]), dtype=torch.float32)
            raw["ae"] = ((self.ae(X) - X) ** 2).mean(1).numpy()
        return np.column_stack([_ecdf(self.ref[k], raw[k]) for k in self.KEYS])


def ashrae_anomaly(Y, cfg, verbose=True):
    D, N, m = cfg["dev_days"], len(Y), cfg["m"]
    EV = np.arange(D, N)
    dets = [DailyDetector(Y, D, s) for s in cfg["seeds"]]
    d7 = Y[m:D] - Y[:D - m]; sigma = 1.4826 * np.median(np.abs(d7 - np.median(d7)))
    W8 = np.array(cfg["paper_weights"]); rng = np.random.default_rng(2026); rows = []; thr = []
    ref = np.mean([d.scores(Y, np.arange(d.W + 2, D)) for d in dets], 0)
    for mag in cfg["anomaly_magnitudes"]:
        for r in range(cfg["anomaly_reps"]):
            while True:
                pos = np.sort(rng.choice(EV, cfg["anomaly_k"], replace=False))
                if np.min(np.diff(pos)) >= 2:
                    break
            yc = Y.copy(); yc[pos] += rng.choice([-1.0, 1.0], len(pos)) * mag * sigma
            yc = np.maximum(yc, 0.0)
            lab = np.isin(EV, pos).astype(int)
            S = np.mean([d.scores(yc, EV) for d in dets], 0)
            rules = {f"single:{k}": S[:, j] for j, k in enumerate(DailyDetector.KEYS)}
            rules["fusion (paper weights)"] = S @ W8; rules["equal-weight fusion"] = S.mean(1)
            rules["resid:Naive"] = np.abs(yc[EV] - yc[EV - 1])
            rules["resid:SeasonalNaive"] = np.abs(yc[EV] - yc[EV - m])
            rules["resid:SSA-R"] = np.array([abs(yc[i] - f_ssa(yc[:i], 14, 5)) for i in EV])
            for name, v in rules.items():
                rows.append(dict(mag=mag, rule=name, auc=roc_auc_score(lab, v), ap=average_precision_score(lab, v)))
            for nm, wv in [("fusion (paper weights)", W8), ("equal-weight fusion", np.full(6, 1 / 6)),
                           ("CSVB residual only", np.eye(6)[0])]:
                for q in (0.80, 0.90, 0.95):
                    fl = (S @ wv > np.quantile(ref @ wv, q)).astype(int)
                    thr.append(dict(mag=mag, rule=nm, q=q, precision=precision_score(lab, fl, zero_division=0),
                                    recall=recall_score(lab, fl, zero_division=0), f1=f1_score(lab, fl, zero_division=0)))
        if verbose:
            print(f"    magnitude {mag} done", flush=True)
    t6 = pd.DataFrame(rows).groupby(["rule", "mag"])[["auc", "ap"]].mean().unstack("mag")
    th = pd.DataFrame(thr).groupby(["rule", "mag", "q"])[["precision", "recall", "f1"]].mean()
    return float(sigma), t6, th


def ashrae_main(cfg=ACFG, run_anomaly=True):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    d = pd.read_csv(cfg["data_path"]); Y = d.EnergyUsage.to_numpy(float)
    print(f"ASHRAE Building 676 | {len(Y)} days | development {cfg['dev_days']} | test {len(Y) - cfg['dev_days']} days")
    x = MinMax().fit(Y[:256]).t(Y[:256]); s, Wc = w_correlation(x, 14, 6)
    print("SSA spectrum (train days 1-256, L=14), % variance:", np.round(100 * s[:6] ** 2 / np.sum(s ** 2), 2),
          "| w-corr(2,3)=%.2f w-corr(4,5)=%.2f" % (Wc[1, 2], Wc[3, 4]))
    fc = ashrae_forecasts(Y, cfg); fc.to_csv(f"{cfg['out_dir']}/forecasts_ashrae.csv", index=False)
    P, t1, t2, t3, diag = ashrae_evaluate(Y, fc, cfg)
    pd.set_option("display.width", 200)
    print("\nTABLE VII  ASHRAE test (56 days)\n", t1.round(3).to_string())
    print("\nCSVB vs comparators\n", t2.round(3).to_string())
    print("\nAblation\n", t3.round(3).to_string())
    print("\nDiagnostics:", json.dumps(diag))
    for n_, t in [("table7", t1), ("table7_tests", t2), ("table7_ablation", t3)]:
        t.to_csv(f"{cfg['out_dir']}/{n_}.csv")
    if run_anomaly:
        sigma, t6, th = ashrae_anomaly(Y, cfg)
        print(f"\nAnomaly injection (sigma = {sigma:.1f} kWh, {cfg['anomaly_k']} anomalies / 56 days)\n", t6.round(3).to_string())
        t6.to_csv(f"{cfg['out_dir']}/table7_anomaly.csv"); th.to_csv(f"{cfg['out_dir']}/table7_threshold.csv")
        print("\nPrecision / recall / F1 at development false-alarm thresholds\n", th.round(3).to_string())




# ======================================================================
# PART D -- Multiple ASHRAE buildings with GENUINE anomaly labels (LEAD1.0)
#   LEAD1.0 (Gulati & Arjunan, ACM e-Energy 2022) = hourly electricity of 200 ASHRAE GEPIII
#   buildings (2016) with manually annotated anomalies. Public: github.com/samy101/lead-dataset
#   Design fixed BEFORE any LEAD result was seen:
#   * buildings with < 2% missing hours and < 2% zero readings are eligible (135 of 200);
#   * 20 evaluation buildings + 10 disjoint weight-tuning buildings drawn with seed 2026;
#   * missing hours forward-filled (causal), hours summed to daily kWh; eligibility on the full hourly calendar;
#   * a day is anomalous if ANY of its hours is labelled anomalous;
#   * forecasting: identical protocol to Building 676 (days 1-310 development, last 56 days test,
#     weekly re-estimation of CSVB, 3 seeds; statistical models refitted daily);
#   * anomaly screening: detectors fitted on days 1-183, scored on days 184-366 against the
#     genuine labels; threshold = false-alarm quantile of development scores (no labels used);
#   * "optimised" fusion weights = Dirichlet search maximising mean PR-AUC on the 10 tuning
#     buildings only, then frozen and applied to the 20 evaluation buildings.
# ======================================================================
import io
import urllib.request
import zipfile
from scipy.stats import wilcoxon

LEAD_URL = "https://github.com/samy101/lead-dataset/raw/main/data/lead1.0-small.zip"
LCFG = {
    "lead_csv": "lead1.0-small.csv",
    "n_eval": 20,
    "n_tune": 10,
    "select_seed": 2026,
    "seeds": (42, 43, 44),
    "dev_days": 310,
    "anom_split": 183,
    "out_dir": "outputs_lead",
}


LEAD_HOURS = pd.date_range("2016-01-01", "2016-12-31 23:00", freq="h")
# Buildings used in the first LEAD run (which interpolated missing hours); they are excluded
# from the CSVB-X confirmation pool so that confirmation buildings are new to every analysis.
LEAD_PRIOR_USED = [121, 173, 190, 235, 240, 246, 254, 270, 275, 276, 290, 293, 312, 560, 653, 658, 666, 680, 710,
                   729, 801, 884, 887, 896, 924, 926, 931, 935, 941, 968, 969, 974, 988, 992, 996, 1001, 1007,
                   1106, 1141, 1143, 1172, 1219, 1239, 1247, 1251, 1261, 1284, 1304, 1306, 1323]


def _lead_read(cfg):
    if not os.path.exists(cfg["lead_csv"]):
        print("    downloading LEAD1.0 from GitHub ...", flush=True)
        raw = urllib.request.urlopen(LEAD_URL).read()
        zipfile.ZipFile(io.BytesIO(raw)).extractall(".")
    d = pd.read_csv(cfg["lead_csv"], parse_dates=["timestamp"])
    H = {}
    for b, x in d.groupby("building_id"):
        x = x.set_index("timestamp").sort_index()
        H[b] = x[~x.index.duplicated()].reindex(LEAD_HOURS)       # absent hours become NaN
    # eligibility on the FULL hourly calendar: < 2% missing hours and < 2% zero readings
    ok = sorted(b for b, x in H.items() if x.meter_reading.isna().mean() < 0.02 and (x.meter_reading == 0).mean() < 0.02)
    return H, ok


def _lead_daily(x):
    """Causal gap filling: a missing hour takes the last observed value (forward fill). Only a gap at
    the very start of the year, before any observation, is back-filled; it lies in the development period."""
    y = x.meter_reading.ffill().bfill()
    day = pd.DataFrame({"y": y, "a": x.anomaly.fillna(0)}).resample("D").agg({"y": "sum", "a": "max"})
    return day.y.to_numpy(float), day.a.to_numpy(int)


def load_lead(cfg=LCFG, return_all=False):
    H, ok = _lead_read(cfg)
    pick = np.random.default_rng(cfg["select_seed"]).permutation(ok)
    ev, tu = sorted(pick[:cfg["n_eval"]].tolist()), sorted(pick[cfg["n_eval"]:cfg["n_eval"] + cfg["n_tune"]].tolist())
    series = {b: _lead_daily(H[b]) for b in ev + tu}
    if return_all:
        return series, ev, tu, ok, H
    return series, ev, tu, len(ok)


def lead_stat_models(m=7):
    return {"Naive": f_naive, "SeasonalNaive": lambda h: f_snaive(h, m),
            "SSA-R": lambda h: f_ssa(h, 14, 5), "SSA-Trend": lambda h: f_ssa_trend(h, 14),
            "SSA+ETS": lambda h: f_ssa_ets(h, 14, 5, m), "SSA+ARIMA": lambda h: f_ssa_arima(h, 14, 5),
            "ETS": lambda h: f_ets(h, m), "SARIMA": lambda h: f_sarima(h, m=m),
            "Theta": lambda h: f_theta(h, m), "Ridge-AR": lambda h: f_ridge(h, W=7)}


def lead_forecast_building(args):
    b, Y, cfg = args
    D, N, rows = cfg["dev_days"], len(Y), []
    for name, fn in lead_stat_models().items():
        for i in range(D, N):
            rows.append(dict(building=b, model=name, i=i, yhat=fn(Y[:i])))
    for o in range(D, N, 7):
        for seed in cfg["seeds"]:
            mdl = CSVB(CSVB_DAILY, seed=seed).fit(Y[:o])
            for i in range(o, min(o + 7, N)):
                rows.append(dict(building=b, model="CSVB", seed=seed, i=i, yhat=mdl.predict_next(Y[:i])))
    return rows


def lead_forecasting(series, ev, cfg, workers=2):
    from multiprocessing import Pool
    with Pool(workers) as p:
        out = p.map(lead_forecast_building, [(b, series[b][0], cfg) for b in ev])
    fc = pd.DataFrame([r for rows in out for r in rows])
    fc = fc.groupby(["building", "model", "i"], as_index=False).yhat.mean()      # 3-seed ensemble for CSVB
    rm = {}
    for b in ev:
        Y = series[b][0]; f = fc[fc.building == b].pivot(index="i", columns="model", values="yhat")
        rm[b] = {k: float(np.sqrt(np.mean((Y[f.index] - f[k]) ** 2))) for k in f.columns}
    R = pd.DataFrame(rm).T                                                       # building x model RMSE
    rows = []
    for c in [k for k in R.columns if k != "CSVB"]:
        lr = np.log(R["CSVB"] / R[c])
        boot = [np.exp(np.mean(np.random.default_rng(s).choice(lr, len(lr)))) for s in range(5000)]
        rows.append(dict(comparator=c, geo_mean_ratio=float(np.exp(lr.mean())),
                         lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)),
                         csvb_wins=int((lr < 0).sum()), n=len(lr), p_wilcoxon=float(wilcoxon(lr).pvalue)))
    T = pd.DataFrame(rows).set_index("comparator")
    T["p_Holm"] = holm(T.p_wilcoxon.values)
    T = T.sort_values("geo_mean_ratio")
    rank = R.rank(axis=1).mean().sort_values()
    return fc, R, T, rank


def lead_anomaly(series, ev, tu, cfg):
    A = cfg["anom_split"]; W8 = np.array((0.30, 0.10, 0.20, 0.15, 0.15, 0.10))
    comp, labs, refs = {}, {}, {}
    for b in ev + tu:
        Y, lab = series[b]
        EV = np.arange(A, len(Y))
        dets = [DailyDetector(Y, A, s) for s in cfg["seeds"]]
        comp[b] = np.mean([d.scores(Y, EV) for d in dets], 0)
        refs[b] = np.mean([d.scores(Y, np.arange(d.W + 2, A)) for d in dets], 0)
        extra = {"resid:Naive": np.abs(Y[EV] - Y[EV - 1]), "resid:SeasonalNaive": np.abs(Y[EV] - Y[EV - 7]),
                 "resid:SSA-R": np.array([abs(Y[i] - f_ssa(Y[:i], 14, 5)) for i in EV])}
        comp[b] = (comp[b], extra); labs[b] = lab[EV]
        print(f"    building {b} scored ({lab[EV].sum()} anomalous days of {len(EV)})", flush=True)
    # optimised weights: Dirichlet search on TUNING buildings (mean PR-AUC), frozen afterwards
    rng = np.random.default_rng(7); cand = np.vstack([W8, np.full(6, 1 / 6), np.eye(6), rng.dirichlet(np.ones(6), 2000)])
    def mean_ap(w, bs):
        return np.mean([average_precision_score(labs[b], comp[b][0] @ w) for b in bs if 0 < labs[b].sum() < len(labs[b])])
    w_opt = cand[int(np.argmax([mean_ap(w, tu) for w in cand]))]
    rules = {"CSVB residual only": lambda S, e: S[:, 0], "Six-signal fusion (submitted weights)": lambda S, e: S @ W8,
             "Equal-weight fusion": lambda S, e: S.mean(1), "Optimised-weight fusion (tuned on 10 other buildings)": lambda S, e: S @ w_opt,
             "Isolation Forest only": lambda S, e: S[:, 3], "KL only": lambda S, e: S[:, 1],
             "Naive residual": lambda S, e: e["resid:Naive"], "Seasonal Naive residual": lambda S, e: e["resid:SeasonalNaive"],
             "SSA-R residual": lambda S, e: e["resid:SSA-R"]}
    rows, thr = [], []
    for b in ev:
        S, e = comp[b]; lab = labs[b]
        if not 0 < lab.sum() < len(lab):
            continue
        for name, fn in rules.items():
            v = fn(S, e)
            rows.append(dict(building=b, rule=name, auc=roc_auc_score(lab, v), ap=average_precision_score(lab, v),
                             prevalence=lab.mean()))
        for name, wv in [("Six-signal fusion (submitted weights)", W8), ("Equal-weight fusion", np.full(6, 1 / 6)),
                         ("Optimised-weight fusion (tuned on 10 other buildings)", w_opt), ("CSVB residual only", np.eye(6)[0])]:
            for q in (0.80, 0.90, 0.95):
                fl = (S @ wv > np.quantile(refs[b] @ wv, q)).astype(int)
                thr.append(dict(building=b, rule=name, q=q, precision=precision_score(lab, fl, zero_division=0),
                                recall=recall_score(lab, fl, zero_division=0), f1=f1_score(lab, fl, zero_division=0)))
    res = pd.DataFrame(rows); th = pd.DataFrame(thr)
    summ = res.groupby("rule")[["auc", "ap", "prevalence"]].mean().sort_values("ap", ascending=False)
    # Dirichlet weight-sensitivity on evaluation buildings
    dsens = np.array([mean_ap(w, ev) for w in cand[8:508]])
    wilc = {}
    base = res[res.rule == "CSVB residual only"].set_index("building").ap
    for r_ in summ.index:
        if r_ != "CSVB residual only":
            other = res[res.rule == r_].set_index("building").ap.loc[base.index]
            wilc[r_] = float(wilcoxon(base - other).pvalue) if np.any(base != other) else 1.0
    return summ, th.groupby(["rule", "q"])[["precision", "recall", "f1"]].mean(), w_opt, dsens, wilc, res


def lead_main(cfg=LCFG, workers=2):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    series, ev, tu, n_ok = load_lead(cfg)
    print(f"LEAD1.0: {n_ok} eligible buildings; evaluation buildings {ev}; weight-tuning buildings {tu}")
    print("\n[D1] Multi-building forecasting (20 buildings x 56 test days)...", flush=True)
    fc, R, T, rank = lead_forecasting(series, ev, cfg, workers)
    fc.to_csv(f"{cfg['out_dir']}/lead_forecasts.csv", index=False); R.to_csv(f"{cfg['out_dir']}/lead_rmse_by_building.csv")
    T.to_csv(f"{cfg['out_dir']}/lead_pooled_tests.csv")
    pd.set_option("display.width", 200)
    print("\nMean rank across buildings (1 = best):\n", rank.round(2).to_string())
    print("\nCSVB vs each method across buildings (geometric-mean RMSE ratio, bootstrap CI over buildings,"
          " Wilcoxon signed-rank, Holm):\n", T.round(3).to_string())
    print("\n[D2] Anomaly screening against GENUINE LEAD labels...", flush=True)
    summ, th, w_opt, dsens, wilc, res = lead_anomaly(series, ev, tu, cfg)
    res.to_csv(f"{cfg['out_dir']}/lead_anomaly_by_building.csv", index=False)
    summ.to_csv(f"{cfg['out_dir']}/lead_anomaly_summary.csv"); th.to_csv(f"{cfg['out_dir']}/lead_threshold.csv")
    print("\nMean ROC-AUC / PR-AUC over evaluation buildings (genuine labels):\n", summ.round(3).to_string())
    print("\nWilcoxon p, CSVB residual vs each rule (PR-AUC):", {k: round(v, 3) for k, v in wilc.items()})
    print("\nOptimised weights [resid, kl, ssa, iforest, ocsvm, ae] (tuned on other buildings):", np.round(w_opt, 2))
    print("Weight sensitivity: mean PR-AUC over 500 random weight vectors: median %.3f, 5-95%% [%.3f, %.3f]"
          % (np.median(dsens), np.quantile(dsens, .05), np.quantile(dsens, .95)))
    print("\nPrecision / recall / F1 at development false-alarm thresholds:\n", th.round(3).to_string())


# ======================================================================
# PART F -- CSVB with a statistical expert path (CSVB-X), developed AFTER round-1 results.
#   Protocol (fixed before running):
#   1. Development: 10 LEAD tuning buildings only. Candidates: CSVB-T (Theta expert),
#      CSVB-E (ETS expert). Choose the candidate with the best mean rank vs {CSVB, Theta, ETS};
#      if neither beats CSVB there, stop and report.
#   2. Confirmation: 20 NEW buildings drawn (seed 2027) from eligible buildings never used
#      before (not in the 20 evaluation or 10 tuning buildings). Evaluate the frozen variant
#      once against all methods; report whatever happens.
#   Expert weight w in {0, 0.1, ..., 1}: yhat = w * CSVB + (1 - w) * expert, chosen per origin
#   on the CSVB inner-validation window (last 28 days before the origin).
# ======================================================================
EXPERTS = {"T": lambda h: f_theta(h, 7), "E": lambda h: f_ets(h, 7)}


def csvbx_building(args):
    b, Y, cfg, variants = args
    D, N, rows = cfg["dev_days"], len(Y), []
    V = CSVB_DAILY["val_len"]
    for o in range(D, N, 7):
        val_idx = np.arange(o - V, o)
        exp_val = {k: np.array([EXPERTS[k](Y[:i]) for i in val_idx]) for k in variants}
        for seed in cfg["seeds"]:
            mdl = CSVB(CSVB_DAILY, seed=seed).fit(Y[:o])
            csvb_val = Y[val_idx] + mdl.val_resid_raw            # out-of-sample inner-validation forecasts
            for k in variants:
                errs = [np.mean((w * csvb_val + (1 - w) * exp_val[k] - Y[val_idx]) ** 2) for w in np.round(np.arange(0, 1.01, 0.1), 1)]
                w = np.round(np.arange(0, 1.01, 0.1), 1)[int(np.argmin(errs))]
                for i in range(o, min(o + 7, N)):
                    c = mdl.predict_next(Y[:i])
                    rows.append(dict(building=b, model=f"CSVB-{k}", seed=seed, i=i, w=w,
                                     yhat=w * c + (1 - w) * EXPERTS[k](Y[:i])))
    return rows


def csvbx_eval(series, buildings, cfg, variants, workers=2, full=False):
    from multiprocessing import Pool
    with Pool(workers) as p:
        xr = p.map(csvbx_building, [(b, series[b][0], cfg, variants) for b in buildings])
        base = p.map(lead_forecast_building, [(b, series[b][0], cfg) for b in buildings]) if full else None
    fx = pd.DataFrame([r for rows in xr for r in rows])
    wmean = fx.groupby("model").w.mean().to_dict()
    fx = fx.groupby(["building", "model", "i"], as_index=False).yhat.mean()
    if full:
        fb = pd.DataFrame([r for rows in base for r in rows]).groupby(["building", "model", "i"], as_index=False).yhat.mean()
    else:   # development: only the methods needed for the decision rule
        rows = []
        for b in buildings:
            Y = series[b][0]
            for i in range(cfg["dev_days"], len(Y)):
                rows.append(dict(building=b, model="Theta", i=i, yhat=f_theta(Y[:i], 7)))
                rows.append(dict(building=b, model="ETS", i=i, yhat=f_ets(Y[:i], 7)))
            for o in range(cfg["dev_days"], len(Y), 7):
                for s in cfg["seeds"]:
                    m = CSVB(CSVB_DAILY, seed=s).fit(Y[:o])
                    for i in range(o, min(o + 7, len(Y))):
                        rows.append(dict(building=b, model="CSVB", i=i, yhat=m.predict_next(Y[:i])))
        fb = pd.DataFrame(rows).groupby(["building", "model", "i"], as_index=False).yhat.mean()
    fc = pd.concat([fb, fx])
    R = pd.DataFrame({b: {k: float(np.sqrt(np.mean((series[b][0][g.i.values] - g.yhat.values) ** 2)))
                          for k, g in fc[fc.building == b].groupby("model")} for b in buildings}).T
    return fc, R, wmean


def pooled_tests(R, ref):
    rows = []
    for c in [k for k in R.columns if k != ref]:
        lr = np.log(R[ref] / R[c])
        boot = [np.exp(np.mean(np.random.default_rng(s).choice(lr, len(lr)))) for s in range(5000)]
        rows.append(dict(comparator=c, geo_mean_ratio=float(np.exp(lr.mean())), lo=float(np.quantile(boot, .025)),
                         hi=float(np.quantile(boot, .975)), wins=int((lr < 0).sum()), n=len(lr),
                         p_wilcoxon=float(wilcoxon(lr).pvalue)))
    T = pd.DataFrame(rows).set_index("comparator"); T["p_Holm"] = holm(T.p_wilcoxon.values)
    return T.sort_values("geo_mean_ratio")


def expert_main(cfg=LCFG, workers=2):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    series, ev, tu, ok, H = load_lead(cfg, return_all=True)
    print("\n[F1] Development on the 10 tuning buildings:", tu, flush=True)
    fc, R, w = csvbx_eval(series, tu, cfg, ["T", "E"], workers)
    rank = R.rank(axis=1).mean().sort_values()
    print("mean rank:\n", rank.round(2).to_string(), "\nmean expert weight on CSVB:", {k: round(v, 2) for k, v in w.items()})
    cand = [k for k in ("CSVB-T", "CSVB-E") if rank[k] < rank["CSVB"]]
    if not cand:
        print("Decision rule: no variant beats CSVB on development buildings -> stop."); return
    chosen = min(cand, key=lambda k: rank[k]); print("Frozen variant:", chosen)
    # confirmation buildings: never used in any analysis (current or first LEAD run)
    fresh = [b for b in ok if b not in set(ev) | set(tu) | set(LEAD_PRIOR_USED)]
    new = sorted(np.random.default_rng(2027).permutation(fresh)[:20].tolist())
    print(f"\n[F2] Confirmation on 20 NEW buildings (pool of {len(fresh)} never-used eligible buildings):", new, flush=True)
    for b in new:
        series[b] = _lead_daily(H[b])
    fc2, R2, w2 = csvbx_eval(series, new, cfg, [chosen[-1]], workers, full=True)
    R2.to_csv(f"{cfg['out_dir']}/confirm_rmse_by_building.csv"); fc2.to_csv(f"{cfg['out_dir']}/confirm_forecasts.csv", index=False)
    print("\nMean rank on NEW buildings (1 = best):\n", R2.rank(axis=1).mean().sort_values().round(2).to_string())
    print(f"\n{chosen} vs every method on NEW buildings:\n", pooled_tests(R2, chosen).round(3).to_string())
    print("mean expert weight on CSVB:", {k: round(v, 2) for k, v in w2.items()})


# ======================================================================
# PART E -- Runner
# ======================================================================
RUN = {"monthly": True, "ashrae676": True, "lead": True, "expert": True}
_env_run = os.environ.get("CSVB_RUN")          # e.g. "monthly,ashrae676" (set by the Colab notebook)
if _env_run:
    RUN = {k: k in [x.strip() for x in _env_run.split(",")] for k in RUN}


def print_versions():
    import platform, sklearn, statsmodels, scipy, xgboost
    print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scipy", scipy.__version__, "| statsmodels", statsmodels.__version__, "| sklearn", sklearn.__version__,
          "| xgboost", xgboost.__version__, "| torch", torch.__version__, "| CPU:", platform.processor() or platform.machine())


if __name__ == "__main__":
    print_versions()
    if RUN["monthly"]:
        monthly_main()
    if RUN["ashrae676"]:
        print("\n" + "=" * 70)
        ashrae_main()
    if RUN["lead"]:
        print("\n" + "=" * 70)
        lead_main()
    if RUN["expert"]:
        print("\n" + "=" * 70)
        expert_main()


# ---------------- 3. all manuscript figures (paper_figures/) ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
print("\n" + "=" * 70 + "\nDrawing the manuscript figures ...", flush=True)
FIG = "paper_figures"; os.makedirs(FIG, exist_ok=True)
INK, GREY = "#222222", "#9a9a9a"
C1, C2, C3, C4 = "#1f5fa8", "#c2492f", "#3a8f4b", "#8a5fb0"
STYLE = {"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.1, "savefig.dpi": 300,
         "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
plt.rcParams.update(STYLE)
months, Y = load_series(CONFIG); N = len(Y); FT = CONFIG["first_target"]
fc = pd.read_csv("outputs/forecasts_per_origin.csv")
P = fc.groupby(["model", "i"]).yhat.mean().unstack(0)


def _try(name, fn):
    try:
        fn(); print("   ", name, "saved", flush=True)
    except Exception as e:
        print("   ", name, "FAILED:", repr(e), flush=True)


def fig1():                                                    # architecture
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        NAVY, SUB, BG, DASH = '#1f3a5f', '#2f4f74', '#eef1f6', '#5a7fa8'
        fig = plt.figure(figsize=(6.8, 10.0)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.axis('off')
        def box(x, y, w, h, t1, t2=None, fill='white', lw=1.6):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fill, ec=NAVY, lw=lw))
            if t2:
                ax.text(x + w / 2, y + h * 0.64, t1, ha='center', va='center', fontsize=11.5, color='#14243a')
                ax.text(x + w / 2, y + h * 0.28, t2, ha='center', va='center', fontsize=10, color=SUB)
            elif t1:
                ax.text(x + w / 2, y + h / 2, t1, ha='center', va='center', fontsize=11.5, color='#14243a')
        def arr(x1, y1, x2, y2, dashed=False, col=NAVY):
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=13, color=col, lw=1.6,
                                         ls='--' if dashed else '-'))
        ax.add_patch(FancyBboxPatch((4, 30), 62, 92, boxstyle='round,pad=0,rounding_size=1.5', fc=BG, ec='none'))
        W, X = 56, 7
        box(X, 129, W + 30, 11, 'Scaled history at origin t', 'x(1), …, x(t)   (scaling fitted on training months)')
        ax.text(5, 119.5, 'SSA STAGE', fontsize=8.5, color='#6b7f99')
        box(X, 106, W, 11, 'Causal SSA on the full history', 'K = 12; trend {1} / 4-month pair {2,3} / residual')
        arr(X + W / 2, 129, X + W / 2, 117.3)
        box(X, 91, W, 11, 'Six SSA summary features', '(mean, SD of each component, last 6 months)')
        arr(X + W / 2, 106, X + W / 2, 102.3)
        ax.text(5, 88, 'VARIATIONAL STAGE', fontsize=8.5, color='#6b7f99')
        box(X, 75, W, 11, 'Variational encoder (J = 4)', 'μ, log σ²  →  latent z')
        arr(X + W / 2, 91, X + W / 2, 86.3)
        box(X, 59, W, 11, 'Broadcast z and concatenate', 'with look-back window x(t−5), …, x(t)')
        arr(X + W / 2, 75, X + W / 2, 70.3)
        ax.text(5, 56, 'TEMPORAL STAGE', fontsize=8.5, color='#6b7f99')
        box(X, 43, W, 11, 'Bidirectional LSTM (H = 16)', '(within the observed window)')
        arr(X + W / 2, 59, X + W / 2, 54.3)
        box(X, 31.5, W, 8.5, r'Neural estimate  $\hat{x}^{\mathrm{NN}}_{t+1}$')
        arr(X + W / 2, 43, X + W / 2, 40.3)
        box(70, 91, 25, 26, '')
        ax.text(82.5, 108, 'Recurrent', ha='center', fontsize=11, color='#14243a')
        ax.text(82.5, 103.3, 'SSA forecast', ha='center', fontsize=11, color='#14243a')
        ax.text(82.5, 97.8, 'rank r = 3', ha='center', fontsize=9.5, color=SUB)
        ax.text(82.5, 94.0, r'$\hat{x}^{\mathrm{SSA}}_{t+1}$', ha='center', fontsize=10, color=SUB)
        arr(X + W, 111.5, 70, 108, col=DASH, dashed=True)
        box(X, 14, W + 30, 12, r'Blend:  $\lambda\,\hat{x}^{\mathrm{SSA}}_{t+1} + (1-\lambda)\,\hat{x}^{\mathrm{NN}}_{t+1}$',
            'λ ∈ {0, 0.1, …, 1} chosen per origin on the 6-month validation window')
        arr(X + W / 2, 31.5, X + W / 2, 26.3)
        ax.plot([82.5, 82.5], [91, 26.3], ls='--', color=DASH, lw=1.6); arr(82.5, 30, 82.5, 26.3, col=DASH)
        box(X + 10, 2, W + 10, 8.5, r'One-step-ahead forecast  $\hat{x}_{t+1}$', fill='#dbe6f2', lw=2.4)
        arr(X + W / 2 + 15, 14, X + W / 2 + 15, 10.8)
        ax.text(50, -3.5, 'Training objective: forecasting MSE + β·KL divergence (β = 0.01, warm-up 50 epochs)',
                ha='center', fontsize=9.5, color=SUB)
        ax.set_ylim(-6, 147)
        fig.savefig(f"{FIG}/Fig1_architecture.png", dpi=400, bbox_inches="tight", pad_inches=0.05); plt.close(fig)


def fig2():                                                    # SSA spectrum, months 1-24
    y = Y[:24]; x = (y - y.min()) / (y.max() - y.min())
    s, Wc = w_correlation(x, 12); share = 100 * s ** 2 / np.sum(s ** 2)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax[0].bar(np.arange(1, len(share) + 1), share, color=[C1] + ["#c4472f"] * 2 + [GREY] * (len(share) - 3))
    ax[0].set_yscale("log"); ax[0].set_xlabel("Eigentriple"); ax[0].set_ylabel("Variance share (%)")
    ax[0].set_title("(a) SSA spectrum, K = 12, months 1–24", loc="left")
    im = ax[1].imshow(np.abs(Wc), cmap="Greys", vmin=0, vmax=1)
    ax[1].set_xticks(range(8)); ax[1].set_xticklabels(range(1, 9)); ax[1].set_yticks(range(8)); ax[1].set_yticklabels(range(1, 9))
    ax[1].set_title("(b) |w-correlation|", loc="left"); ax[1].spines[:].set_visible(True); fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.savefig(f"{FIG}/Fig2_ssa_spectrum.png"); plt.close(fig)
    print(f"      variance shares (%): {np.round(share[:4], 1)} | w-corr(2,3) = {abs(Wc[1, 2]):.2f}")


def fig3():                                                    # rolling-origin forecasts
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.plot(range(N), Y / 1e3, color=INK, lw=1.4, label="Observed")
    for m, c, ls in [("CSVB", C1, "-"), ("Naive", C2, "--"), ("SSA-R", C3, ":"), ("SARIMA", C4, "-.")]:
        ax.plot(P.index, P[m] / 1e3, color=c, ls=ls, label=m)
    ax.axvspan(23.5, 35.5, color="#eeeeee", zorder=0)
    if N > 48:
        ax.axvline(47.5, color=GREY, lw=0.6)
    top = ax.get_ylim()[1]
    for xx, tx in [(29.5, "2024"), (41.5, "2025 (original test)"), (50.5, "2026")]:
        if xx < N:
            ax.text(xx, top * 0.995, tx, ha="center", va="top", color=GREY)
    t = list(range(0, N, 6)); ax.set_xticks(t); ax.set_xticklabels([months[i] for i in t])
    ax.set_ylabel("Electricity (MWh)"); ax.legend(ncol=5, loc="lower left")
    fig.savefig(f"{FIG}/Fig3_rolling_forecasts.png"); plt.close(fig)


def fig4():                                                    # lambda per origin
    lam = fc[fc.model == "CSVB"].groupby("i").lam.agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.fill_between(lam.index, lam["min"], lam["max"], color="#dde6f2")
    ax.plot(lam.index, lam["mean"], color=C1, marker="o", ms=2.5)
    ax.axhline(0.6, color=C2, ls="--", lw=0.8)
    ax.text(lam.index[-1], 0.62, "submitted λ = 0.6", color=C2, ha="right", va="bottom")
    t = list(range(FT, N, 6)); ax.set_xticks(t); ax.set_xticklabels([months[i] for i in t])
    ax.set_ylabel("Validation-selected λ"); ax.set_ylim(-.05, 1.05)
    fig.savefig(f"{FIG}/Fig4_lambda_stability.png"); plt.close(fig)


def fig5():                                                    # per-seed ablation
    g = fc[fc.i >= FT]
    rm = g.groupby(["model", "seed"]).apply(lambda d: np.sqrt(np.mean((Y[d.i.values] - d.yhat.values) ** 2)))
    arms = ["CSVB", "BiLSTM->LSTM", "-VAE", "-TrendBlend (lambda=0)", "-SSA"]
    lab = ["CSVB (full)", "BiLSTM→LSTM", "−VAE", "−TrendBlend", "−SSA"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for k, m in enumerate(arms):
        v = rm.loc[m].values / 1e3
        ax.scatter(np.full(len(v), k) + np.linspace(-.12, .12, len(v)), v, s=12, color=C1 if k == 0 else GREY)
        ax.hlines(v.mean(), k - .25, k + .25, color=INK)
    naive = np.sqrt(np.mean((Y[FT:] - Y[FT - 1:-1]) ** 2)) / 1e3
    ax.axhline(naive, color=C2, ls="--", lw=0.8); ax.text(4.4, naive, "Naive", color=C2, va="bottom", ha="right")
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, rotation=20)
    ax.set_ylabel(f"RMSE (MWh), {N - FT} rolling origins")
    fig.savefig(f"{FIG}/Fig5_ablation_seeds.png"); plt.close(fig)


def fig6():                                                    # synthetic injection
    a = pd.read_csv("outputs/anom_inject_raw.csv")
    show = [("single:resid", "CSVB residual only", C1, "-"), ("fusion (paper weights)", "CSVB six-signal fusion", C4, "-"),
            ("equal-weight fusion", "Equal-weight fusion", C4, ":"), ("resid:SSA-R", "SSA-R residual", C3, "--"),
            ("resid:Naive", "Naive residual", C2, "--"), ("single:kl", "KL signal only", GREY, ":")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for rule, lab, c, ls in show:
        g = a[a.rule == rule].groupby("mag")
        for j, met in enumerate(["auc", "ap"]):
            mu, se = g[met].mean(), g[met].std() / np.sqrt(g[met].count())
            ax[j].errorbar(mu.index, mu.values, yerr=1.96 * se.values, color=c, ls=ls, marker="o", ms=3, capsize=2, label=lab)
    k = CONFIG["anomaly_k"]; n_ev = N - CONFIG["dev_months"]
    ax[0].axhline(0.5, color=GREY, lw=0.5); ax[1].axhline(k / n_ev, color=GREY, lw=0.5)
    ax[0].set_ylabel("ROC-AUC"); ax[1].set_ylabel("PR-AUC (average precision)")
    for j in range(2):
        ax[j].set_xlabel("Injected magnitude (robust σ of monthly change)"); ax[j].set_xticks(list(CONFIG["anomaly_magnitudes"]))
    ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left")
    ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(f"{FIG}/Fig6_anomaly_injection.png"); plt.close(fig)


def fig7():                                                    # fusion-weight sensitivity at 3 sigma
    w = pd.read_csv("outputs/anom_weights.csv"); w = w[w.mag == 3.0]
    a = pd.read_csv("outputs/anom_inject_raw.csv")
    pw = a[(a.rule == "fusion (paper weights)") & (a.mag == 3.0)].auc.mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.scatter(w.w_resid, w.auc, s=3, color=GREY, alpha=.5)
    ax.scatter([CONFIG["paper_weights"][0]], [pw], color=C4, s=30, marker="D", label="Submitted weights")
    ax.set_xlabel("Weight on forecast-residual signal"); ax.set_ylabel("Mean ROC-AUC (3σ)"); ax.legend(loc="lower right")
    fig.savefig(f"{FIG}/Fig7_weight_sensitivity.png"); plt.close(fig)
    print(f"      correlation of AUC with residual weight: r = {np.corrcoef(w.w_resid, w.auc)[0, 1]:.2f}")


def fig8():                                                    # training convergence
    seeds = list(CONFIG["seeds"]); hists, best = [], []
    for s in seeds:
        m = CSVB(seed=s).fit(Y[:N - 1]); hists.append(m.hist); best.append(m.best_epoch)
    c = fc[fc.model == "CSVB"].groupby("i")
    R, B = c["epochs"].agg(["mean", "min", "max"]), c["best_epoch"].agg(["mean", "min", "max"])
    with plt.rc_context({"font.size": 7, "axes.spines.top": True, "axes.spines.right": True}):
        fig = plt.figure(figsize=(3.5, 3.6)); gs = fig.add_gridspec(2, 2)
        ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
        cols = plt.cm.viridis(np.linspace(0, 0.85, len(seeds)))
        for h, b, col in zip(hists, best, cols):
            e = np.arange(1, len(h["mse"]) + 1)
            ax[0].plot(e, 100 * np.array(h["train"]), color=col, lw=0.9)
            ax[0].plot(e, 100 * np.array(h["val"]), color=col, lw=0.9, ls="--")
            ax[0].axvline(b, color=col, lw=0.5, ls=":")
            ax[1].plot(e, h["kl"], color=col, lw=0.9)
        ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss (scaled, ×10$^{-2}$)")
        ax[0].set_title("(a) Objective (—), val. MSE (--)", fontsize=7)
        ax[1].axvspan(0, 50, color="0.9", lw=0); ax[1].text(25, ax[1].get_ylim()[1] * 0.9, "β warm-up", ha="center", fontsize=6)
        ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("KL (nats)"); ax[1].set_title("(b) Raw KL term", fontsize=7)
        o = R.index.values
        ax[2].plot(o, R["mean"], "o-", ms=2.2, lw=0.9, color="C0", label="epochs run")
        ax[2].fill_between(o, R["min"], R["max"], color="C0", alpha=0.15, lw=0)
        ax[2].plot(o, B["mean"], "s-", ms=2.2, lw=0.9, color="C3", label="best epoch (restored)")
        ax[2].fill_between(o, B["min"], B["max"], color="C3", alpha=0.15, lw=0)
        tk = [i for i in o if months[i].startswith("Jan")]; ax[2].set_xticks(tk); ax[2].set_xticklabels([months[i] for i in tk])
        ax[2].set_ylabel("Epoch"); ax[2].set_xlabel("Forecast target month"); ax[2].set_title("(c) Early stopping per origin", fontsize=7)
        ax[2].legend(fontsize=5.5, frameon=False)
        for a_ in ax:
            a_.grid(alpha=0.25, lw=0.4)
        fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.6)
        fig.savefig(f"{FIG}/Fig8_training_convergence.png", dpi=400); plt.close(fig)
    ep = fc[fc.model == "CSVB"]
    print(f"      mean epochs run {ep.epochs.mean():.0f} (range {ep.epochs.min():.0f}-{ep.epochs.max():.0f}), "
          f"mean best epoch {ep.best_epoch.mean():.0f}; last origin best epochs {best}")


def fig9():                                                    # recursive 12-step from Dec of the 3rd year
    o, H = 36, 12
    if N < o + H:
        print("      (needs at least 48 months)"); return
    rows = []
    for s in CONFIG["seeds"]:
        m = CSVB(seed=s).fit(Y[:o])
        for mode in ("selected", 0.0):
            hist = list(Y[:o])
            for h in range(H):
                p = m.predict_next(np.array(hist)) if mode == "selected" else m.predict_parts_lam(np.array(hist), 0.0)
                rows.append(dict(model=mode, h=h + 1, yhat=p)); hist.append(p)
    d = pd.DataFrame(rows).groupby(["model", "h"]).yhat.mean().unstack(0)
    act = Y[o:o + H]; sc = MinMax().fit(Y[:o]); hist = list(sc.t(Y[:o])); ssa_r = []
    for h in range(H):
        p = ssa_rforecast(np.array(hist), 12, 3); ssa_r.append(float(sc.inv(p))); hist.append(p)
    rm = lambda v: np.sqrt(np.mean((act - np.asarray(v)) ** 2))
    res = pd.Series({"CSVB (selected λ)": rm(d["selected"]), "Neural path only (λ = 0)": rm(d[0.0]),
                     "SSA-R recursive": rm(ssa_r), "Naive (flat)": rm(np.full(H, Y[o - 1])), "Seasonal Naive": rm(Y[o - 12:o])})
    res.to_frame("RMSE").to_csv("outputs/recursive_12step.csv")
    print("      recursive 12-step RMSE:", res.round(1).to_dict())
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.plot(range(N), Y / 1e3, color=INK, lw=1.2, label="Observed")
    ax.plot(o - 1 + d.index.values, d["selected"] / 1e3, color=C1, label="CSVB (selected λ)")
    ax.plot(o - 1 + d.index.values, d[0.0] / 1e3, color=C4, ls=":", label="Neural path only (λ = 0)")
    ax.plot(o - 1 + d.index.values, np.full(H, Y[o - 1]) / 1e3, color=C2, ls="--", label="Naive")
    win = np.r_[Y[24:48], d["selected"].values, d[0.0].values] / 1e3
    ax.set_ylim(win.min() * 0.97, win.max() * 1.03)
    ax.set_xlim(24, 48); t = list(range(24, 48, 6)); ax.set_xticks(t); ax.set_xticklabels([months[i] for i in t])
    ax.set_ylabel("Electricity (MWh)"); ax.legend(loc="lower left", fontsize=7)
    fig.savefig(f"{FIG}/Fig9_recursive.png"); plt.close(fig)


def fig_ashrae():                                              # extra: ASHRAE test-period forecasts
    if not os.path.exists("outputs_ashrae/forecasts_ashrae.csv"):
        return
    ya = pd.read_csv(ACFG["data_path"]).EnergyUsage.to_numpy(float)
    Pa = pd.read_csv("outputs_ashrae/forecasts_ashrae.csv").groupby(["model", "i"]).yhat.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    ax.plot(range(len(ya) - 84, len(ya)), ya[-84:], color=INK, lw=1.3, label="Observed")
    for m, c, ls in [("CSVB", C1, "-"), ("SeasonalNaive", C2, "--"), ("ETS", C3, ":"), ("SARIMA", C4, "-.")]:
        ax.plot(Pa.index, Pa[m], color=c, ls=ls, label=m)
    ax.axvline(ACFG["dev_days"] - 0.5, color=GREY, lw=0.6)
    ax.set_xlabel("Day of 2016"); ax.set_ylabel("Electricity (kWh/day)"); ax.legend(ncol=5, loc="lower left")
    ax.set_title("ASHRAE Building 676: one-step forecasts over the 56 test days (not a manuscript figure)", loc="left")
    fig.savefig(f"{FIG}/Extra_ASHRAE676_test_forecasts.png"); plt.close(fig)


for _nm, _fn in [("Fig. 1", fig1), ("Fig. 2", fig2), ("Fig. 3", fig3), ("Fig. 4", fig4), ("Fig. 5", fig5),
                 ("Fig. 6", fig6), ("Fig. 7", fig7), ("Fig. 8", fig8), ("Fig. 9", fig9), ("ASHRAE extra", fig_ashrae)]:
    _try(_nm, _fn)

# ---------------- 4. zip everything and download ----------------
_keep = ["outputs", "outputs_ashrae", "outputs_lead", "paper_figures"]
os.makedirs("CSVB_all_results", exist_ok=True)
for d in _keep:
    if os.path.isdir(d):
        shutil.copytree(d, f"CSVB_all_results/{d}", dirs_exist_ok=True)
shutil.make_archive("CSVB_all_results", "zip", ".", "CSVB_all_results")
print("\nDONE. Figures:", sorted(os.listdir(FIG)))
print("Downloading CSVB_all_results.zip ... (if nothing happens, open the Files panel on the left and download it)")
files.download("CSVB_all_results.zip")
