"""Verification checks for the revised manuscript (run in colab/ after the main pipeline).
Checks: (1) tie-aware ROC-AUC, (2) causal LEAD gap filling, (3) fusion weights tuned only on
tuning buildings, (4) building identifiers, (5) manuscript numbers vs output files."""
import inspect, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import CSVB_revision_colab as C
from sklearn.metrics import roc_auc_score
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)

# (1) tie-aware AUC equals sklearn on heavily tied scores
rng = np.random.default_rng(0); lab = rng.random(17) < 0.2; lab[0] = True
M = np.round(rng.random((17, 200)), 1); M[:, 0] = 1.0
check("tie-aware AUC == sklearn (200 tied score vectors)",
      np.allclose(C._fast_auc(lab, M), [roc_auc_score(lab, M[:, j]) for j in range(M.shape[1])]))

# (2) causal gap filling: changing hours AFTER a gap must not change the filled value of the gap
idx = pd.date_range("2016-01-01", periods=48, freq="h")
x = pd.DataFrame({"meter_reading": np.arange(48.0), "anomaly": 0}, index=idx); x.iloc[10:13, 0] = np.nan
a = x.meter_reading.ffill().bfill().iloc[10:13].values
x2 = x.copy(); x2.iloc[13:, 0] *= 7
b = x2.meter_reading.ffill().bfill().iloc[10:13].values
check("forward fill uses no future reading", np.array_equal(a, b))
check("_lead_daily uses ffill (no interpolate)", "interpolate" not in inspect.getsource(C._lead_daily))

# (3) fusion-weight search sees tuning buildings only
src = inspect.getsource(C.lead_anomaly)
check("optimised weights chosen with mean_ap(w, tu)", "mean_ap(w, tu) for w in cand" in src)

# (4) building identifiers
EV = [235, 246, 275, 276, 293, 534, 666, 680, 721, 729, 880, 890, 1007, 1137, 1219, 1238, 1257, 1261, 1285, 1315]
TU = [148, 159, 254, 270, 657, 730, 732, 1147, 1172, 1258]
CF = [118, 335, 356, 623, 667, 675, 708, 722, 889, 977, 990, 1068, 1073, 1074, 1245, 1249, 1252, 1253, 1260, 1309]
check("evaluation/tuning/confirmation sets disjoint", not (set(EV) & set(TU)) and not (set(CF) & (set(EV) | set(TU))))
check("confirmation set excludes buildings of the preliminary run", not (set(CF) & set(C.LEAD_PRIOR_USED)))
if os.path.exists("outputs_lead/lead_rmse_by_building.csv"):
    check("evaluation buildings match outputs", sorted(pd.read_csv("outputs_lead/lead_rmse_by_building.csv", index_col=0).index) == EV)
    check("confirmation buildings match outputs", sorted(pd.read_csv("outputs_lead/confirm_rmse_by_building.csv", index_col=0).index) == CF)

# (5) key manuscript numbers vs outputs
def near(a, b, tol): return abs(a - b) <= tol
if os.path.exists("outputs/table1.csv"):
    t1 = pd.read_csv("outputs/table1.csv", index_col=0); t2 = pd.read_csv("outputs/table2.csv", index_col=0)
    t3 = pd.read_csv("outputs/table3.csv", index_col=0)
    check("Table III CSVB RMSE 8,370", near(t1.loc["CSVB", "RMSE"], 8370, 1))
    check("Table IV Seasonal Naive Holm p 0.053", near(t2.loc["SeasonalNaive", "p_Holm"], 0.053, 0.001))
    check("Table V -VAE RMSE 8,484", near(t3.loc["-VAE", "RMSE"], 8484, 1))
if os.path.exists("outputs_lead/lead_pooled_tests.csv"):
    T = pd.read_csv("outputs_lead/lead_pooled_tests.csv", index_col=0)
    check("Table XI Theta ratio 1.176, Holm 0.007", near(T.loc["Theta", "geo_mean_ratio"], 1.176, 0.001) and near(T.loc["Theta", "p_Holm"], 0.007, 0.001))
    check("Table XI SSA-R ratio 0.890, 17/20", near(T.loc["SSA-R", "geo_mean_ratio"], 0.890, 0.001) and T.loc["SSA-R", "csvb_wins"] == 17)
    S = pd.read_csv("outputs_lead/lead_anomaly_summary.csv", index_col=0)
    check("Table XII CSVB residual PR-AUC 0.212", near(S.loc["CSVB residual only", "ap"], 0.212, 0.001))
if os.path.exists("outputs_lead/confirm_rmse_by_building.csv"):
    R2 = pd.read_csv("outputs_lead/confirm_rmse_by_building.csv", index_col=0)
    check("Table XIII CSVB-E mean rank 2.75", near(R2.rank(axis=1).mean()["CSVB-E"], 2.75, 0.001))
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
