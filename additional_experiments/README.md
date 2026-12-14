# Additional experiments (Section VI-K, Tables XIV-XV)

Five experiments added in the final revision. They import the released pipeline (`../colab/CSVB_revision_colab.py`)
unchanged. `csvb_exp.CSVBx.fit` is a line-for-line copy of `CSVB.fit` with two additions only: an optional cyclical KL
warm-up (`warmup="cyclical"`: 100-epoch cycles, beta ramped over the first 50 epochs of each) and per-dimension KL
diagnostics. With the default settings it reproduces Table III exactly (CSVB 8,370 kWh over 29 origins).

| Exp. | What | Where |
|---|---|---|
| 1 | Forecast kWh per calendar day and per weekday (Mon-Fri), rescale by the target month's day count | `csvb_exp.series_for` |
| 2 | CSVB + ETS + Naive, simplex weights from past errors, shrunk toward equal weights; alpha chosen per origin | `analyze_additional.py` |
| 3 | Jun-Nov 2026 forecast prospectively (origins 54-59), every model refitted monthly | all runs use 35 origins |
| 4 | 54 configurations: beta {1e-4,1e-3,5e-3,1e-2} x J {2,4,8} x H {8,16} x warm-up {linear,cyclical} + deterministic encoder; seeds 42-44; nested chronological selection | `run_additional.py` |
| 5 | Rolling median/MAD residual score A_t under the Table VII (plant) and Table X (Building 676) injection protocols | `exp5_anomaly.py` |

Run (about 45 min on 2 CPU cores):

    CSVB_DATA=path/to/data1_clean.csv python run_additional.py
    CSVB_DATA=path/to/data1_clean.csv python analyze_additional.py

`results/` holds the aggregate outputs used in the paper. Per-origin forecasts are written to `results_additional/`
and are not released (persistence forecasts would reveal the confidential monthly values).
The plant file must contain the 59 months Jan-2022 .. Nov-2026.
