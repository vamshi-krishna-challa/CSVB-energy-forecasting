
"""Experiments 1-5 for the CSVB revision. Imports the authors' own library (CSVB_revision_colab.py)
unchanged; CSVBx.fit is a line-for-line copy of CSVB.fit with two additions: an optional cyclical
KL warm-up and per-dimension KL diagnostics. With warmup="linear" it is identical to CSVB.fit."""
import os, sys, copy, time, numpy as np, pandas as pd, torch
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "colab")
if SRC not in sys.path: sys.path.insert(0, SRC)
import CSVB_revision_colab as F
torch.set_num_threads(1)
DATA = os.environ.get("CSVB_DATA", os.path.join(SRC, "data1_clean.csv"))   # confidential plant series, not included

def _read(path):
    d = pd.read_csv(path)
    if "Billing Month" in d.columns:            # original export: "22-Jan", "222,790"
        d["date"] = pd.to_datetime(d["Billing Month"], format="%y-%b"); d["EnergyUsage"] = d["Energy Usage (kWh)"]
    else:
        d["date"] = pd.to_datetime(d["Date"])
    d = d.sort_values("date").reset_index(drop=True)
    d["EnergyUsage"] = d["EnergyUsage"].astype(str).str.replace(",", "").astype(float)
    return d

def load_plant(path=DATA):
    d = _read(path); Y = d["EnergyUsage"].to_numpy()
    D = d.date.dt.days_in_month.to_numpy(float)     # calendar days: proxy for billing-period length
    return d.date.dt.strftime("%b-%y").tolist(), Y, D

class CSVBx(F.CSVB):
    def fit(self, y_train):
        cfg = self.cfg; warm = cfg.get("warmup", "linear")
        t0 = time.perf_counter()
        y_train = np.asarray(y_train, float); n = len(y_train); V = cfg["val_len"]
        self.scaler = F.MinMax().fit(y_train[: n - V]); x = self.scaler.t(y_train)
        Wtr, Ftr, Ptr, Ttr = self._samples(x, 0, n - V); Wva, Fva, Pva, Tva = self._samples(x, n - V, n)
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        net = F.CSVBNet(cfg)
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        tw = lambda a: torch.tensor(a, dtype=torch.float32)
        Wt, Ft, Tt = tw(Wtr).unsqueeze(-1), tw(Ftr), tw(Ttr); Wv, Fv, Tv = tw(Wva).unsqueeze(-1), tw(Fva), tw(Tva)
        best, best_state, stale, best_ep = np.inf, copy.deepcopy(net.state_dict()), 0, 0
        for ep in range(cfg["epochs"]):
            net.train(); opt.zero_grad()
            pred, mu, lv = net(Wt, Ft)
            mse = torch.mean((pred - Tt) ** 2)
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
            if not cfg["variational"]: beta = 0.0
            elif warm == "linear": beta = cfg["beta"] * min(1.0, (ep + 1) / 50)
            else: beta = cfg["beta"] * min(1.0, ((ep % 100) + 1) / 50)      # cyclical: 100-epoch cycles, ramp over first 50
            loss = mse + beta * kl; loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            net.eval()
            with torch.no_grad():
                pv, _, _ = net(Wv, Fv); vl = float(torch.mean((pv - Tv) ** 2))
            if vl < best - 1e-10:
                best, best_state, stale, best_ep = vl, copy.deepcopy(net.state_dict()), 0, ep + 1
            else:
                stale += 1
                if ep >= 50 and stale >= cfg["patience"]: break
        net.load_state_dict(best_state); net.eval()
        self.net, self.best_epoch, self.epochs_run = net, best_ep, ep + 1
        with torch.no_grad():
            nn_val = net(Wv, Fv)[0].numpy()
            mu, lv = net.encode(Ft)
            kld = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).mean(0).numpy()   # per-dimension KL (nats), restored weights
        self.kl_dims = kld; self.kl_total = float(kld.sum()); self.active = int((kld > 0.01).sum())
        if cfg["lam"] is not None: self.lam = float(cfg["lam"])
        else:
            errs = [np.mean((l * Pva + (1 - l) * nn_val - Tva) ** 2) for l in cfg["lam_grid"]]
            self.lam = float(cfg["lam_grid"][int(np.argmin(errs))])
        self.val_resid_raw = self.scaler.inv(self.lam * Pva + (1 - self.lam) * nn_val) - self.scaler.inv(Tva)
        self.fit_seconds = time.perf_counter() - t0
        return self

STATS = {"Naive": F.f_naive, "SeasonalNaive": F.f_snaive, "SSA-R": F.f_ssa,
         "SSA-Trend": lambda h: F.f_ssa_trend(h, 12), "SSA+ETS": lambda h: F.f_ssa_ets(h, 12, 3),
         "ARIMA": F.f_arima, "SARIMA": F.f_sarima, "ETS": F.f_ets, "Theta": F.f_theta, "Ridge-AR": F.f_ridge}

def workdays(path=DATA):
    """Mon-Fri days in each calendar month (no holiday calendar available)."""
    s = _read(path).date
    return np.array([np.busday_count(t.date(), (t + pd.offsets.MonthBegin(1)).date()) for t in s], float)

def series_for(scale, Y, D):
    if scale == "daily": return Y / D, D
    if scale == "workday": Wd = workdays(); return Y / Wd, Wd
    return Y.copy(), np.ones(len(Y))

def job_csvb(args):
    """One seed x one scale x all origins; default CSVB (or a grid config)."""
    seed, scale, over, origins, tag = args
    labels, Y, D = load_plant(); y, mult = series_for(scale, Y, D)
    rows = []
    for i in origins:
        m = CSVBx(over, seed=seed).fit(y[:i])
        yhat, nnp, pth, _, _ = m.predict_next(y[:i], return_parts=True)
        vr = m.val_resid_raw * mult[i - m.cfg["val_len"]:i]
        rows.append(dict(tag=tag, scale=scale, seed=seed, i=i, yhat=yhat * mult[i], nn=nnp * mult[i], path=pth * mult[i],
                         lam=m.lam, kl=m.kl_total, active=m.active, epochs=m.epochs_run, best_epoch=m.best_epoch,
                         **{f"vr{k}": v for k, v in enumerate(vr)}))
    return rows

def job_stats(args):
    scale, origins = args
    labels, Y, D = load_plant(); y, mult = series_for(scale, Y, D)
    rows = []
    for i in origins:
        for name, fn in STATS.items():
            if name == "SeasonalNaive" and i < 12: continue
            rows.append(dict(scale=scale, model=name, i=i, yhat=float(fn(y[:i])) * mult[i]))
    return rows
