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

DATA_PATH = "data1_clean.csv"   # Date, EnergyUsage (kWh), EnergyCost


def load_monthly(path=DATA_PATH):
    if str(path).lower().endswith(".csv"):
        d = pd.read_csv(path)
        return list(pd.to_datetime(d["Date"])), d["EnergyUsage"].to_numpy(float)
    d = pd.read_excel(path)
    return list(d["Billing Month"]), d["Energy Usage (kWh)"].to_numpy(float)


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
