
"""Runs the five additional experiments (Section VI-K). Per-origin outputs go to ./results_additional
(keep them private: persistence forecasts reveal the confidential monthly values).
Usage:  CSVB_DATA=path/to/data1_clean.csv python run_additional.py   (about 45 min on 2 CPU cores)"""
import os, sys, itertools, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csvb_exp as X, exp5_anomaly as A
from multiprocessing import Pool
OUT = "results_additional"; os.makedirs(OUT, exist_ok=True)
ORI, VAL = list(range(24, 59)), list(range(18, 59))      # 35 origins (Jan-24 .. Nov-26); stats from month 19 for validation windows

def main():
    with Pool(2) as p:
        # Exp 1-3: monthly totals, per calendar day, per weekday; CSVB seeds 42-46 + baselines
        for sc in ("total", "daily", "workday"):
            rs = p.map(X.job_stats, [(sc, VAL)])
            rc = p.map(X.job_csvb, [(s, sc, {}, ORI, "default") for s in (42, 43, 44, 45, 46)])
            pd.DataFrame([r for x in rs for r in x]).to_csv(f"{OUT}/main_stats_{sc}.csv", index=False)
            pd.DataFrame([r for x in rc for r in x]).to_csv(f"{OUT}/main_csvb_{sc}.csv", index=False)
        # Exp 4: 54 variational configurations x seeds 42-44
        cfgs = [dict(beta=b, latent=j, hidden=h, warmup=w, variational=True)
                for b, j, h, w in itertools.product([0.0001, 0.001, 0.005, 0.01], [2, 4, 8], [8, 16], ["linear", "cyclical"])]
        cfgs += [dict(beta=0.0, latent=j, hidden=h, warmup="linear", variational=False) for j, h in itertools.product([2, 4, 8], [8, 16])]
        pd.DataFrame([dict(cfg=i, **c) for i, c in enumerate(cfgs)]).to_csv(f"{OUT}/grid_cfgs.csv", index=False)
        rows = [r for x in p.imap(X.job_csvb, [(s, "total", c, ORI, ci) for ci, c in enumerate(cfgs) for s in (42, 43, 44)]) for r in x]
        pd.DataFrame(rows).to_csv(f"{OUT}/grid_csvb.csv", index=False)
    # Exp 5: adaptive median/MAD residual scores under the Table VII and Table X injection protocols
    A.run("plant", seeds=(42, 43, 44, 45, 46), reps=200, out=OUT)
    A.run("ashrae", seeds=(42, 43, 44), reps=100, out=OUT)

if __name__ == "__main__":
    main()
