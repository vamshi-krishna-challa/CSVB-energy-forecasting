"""Forecasting experiments: rolling-origin (primary) and fixed-origin (original protocol).

Rolling-origin: for every target month i in FIRST..N-1 the model is refitted on y[:i]
(expanding window) and forecasts y[i] one step ahead. Hyperparameters are fixed a priori
(DEFAULT_CFG); only lambda is chosen per origin on that origin's own inner validation.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from csvb_lib import *
from csvb_lib import _train_nn

OUT = "results"
os.makedirs(OUT, exist_ok=True)
_, Y = load_monthly()
N = len(Y)
FIRST = 24          # first forecast target index (month 25, Jan-2024)
SEEDS = [42, 43, 44, 45, 46]

VARIANTS = {
    "CSVB": {},
    "BiLSTM->LSTM": {"bidirectional": False},
    "-VAE": {"variational": False},
    "-SSA": {"use_ssa": False},
}


def job_csvb(args):
    var, seed, i = args
    m = CSVB(VARIANTS[var], seed=seed).fit(Y[:i])
    yhat, nnp, pth, kl, _ = m.predict_next(Y[:i], return_parts=True)
    return dict(protocol="rolling", model=var, seed=seed, i=i, yhat=yhat, nn=nnp, path=pth,
                lam=m.lam, fit_s=m.fit_seconds, epochs=m.epochs_run, best_epoch=m.best_epoch,
                n_samples=m.n_train_samples)


def job_csvb_fixed(args):
    var, seed = args
    m = CSVB(VARIANTS[var], seed=seed).fit(Y[:36])
    rows = []
    for i in range(36, N):
        t0 = time.perf_counter()
        yhat, nnp, pth, kl, _ = m.predict_next(Y[:i], return_parts=True)
        rows.append(dict(protocol="fixed", model=var, seed=seed, i=i, yhat=yhat, nn=nnp, path=pth,
                         lam=m.lam, fit_s=m.fit_seconds, infer_s=time.perf_counter() - t0,
                         epochs=m.epochs_run, best_epoch=m.best_epoch, n_samples=m.n_train_samples,
                         n_params=n_params(m.net)))
    return rows


NN_BASE = {"LSTM": "lstm", "BiLSTM": "bilstm", "VAE-LSTM": "vaelstm", "Transformer": "transformer"}


def job_nn(args):
    name, seed, i = args
    t0 = time.perf_counter()
    p, npar = _train_nn(NN_BASE[name], Y[:i], seed=seed)
    return dict(protocol="rolling", model=name, seed=seed, i=i, yhat=p, fit_s=time.perf_counter() - t0,
                n_params=npar)


STAT = {"Naive": f_naive, "SeasonalNaive": f_snaive, "SSA-R": f_ssa, "ARIMA": f_arima,
        "SARIMA": f_sarima, "ETS": f_ets, "Theta": f_theta, "Ridge-AR": f_ridge, "XGBoost": f_xgb}


def job_stat(args):
    name, i = args
    t0 = time.perf_counter()
    p = STAT[name](Y[:i])
    return dict(protocol="rolling", model=name, seed=0, i=i, yhat=p, fit_s=time.perf_counter() - t0)


if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    with Pool(2) as pool:
        if which == "stat":
            rows = pool.map(job_stat, [(n, i) for n in STAT for i in range(FIRST, N)])
        elif which == "nn":
            rows = pool.map(job_nn, [(n, s, i) for n in NN_BASE for s in SEEDS for i in range(FIRST, N)])
        elif which == "csvb":
            rows = pool.map(job_csvb, [(v, s, i) for v in VARIANTS for s in SEEDS for i in range(FIRST, N)])
        elif which == "csvb_fixed":
            rows = sum(pool.map(job_csvb_fixed, [(v, s) for v in VARIANTS for s in SEEDS]), [])
    pd.DataFrame(rows).to_csv(f"{OUT}/fc_{which}.csv", index=False)
    print(which, "done", len(rows), "rows", round(time.time() - t0), "s")
