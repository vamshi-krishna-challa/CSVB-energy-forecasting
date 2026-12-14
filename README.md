CSVB -- code for "A Hybrid SSA-Variational-BiLSTM Framework for Monthly Industrial Electricity Forecasting"
Repository: https://github.com/vamshi-krishna-challa/CSVB-energy-forecasting

CSVB - FINAL CODE for the revised manuscript (IEEE Access, Access-2026-40825)
=============================================================================

PUBLIC RELEASE NOTE
  The industrial electricity series is confidential and is not included, and neither are its per-origin
  forecasts (persistence forecasts would reproduce the monthly values). Aggregate result tables are included.
  The ASHRAE Building 676 and LEAD1.0 experiments are fully reproducible from public data.

FOLDERS
  colab/          Main pipeline, one file. Runs in Google Colab (CPU is enough).
                  CSVB_ALL_one_cell_colab.ipynb / .py: everything in ONE Colab cell -- upload your
                  monthly sheet and the ASHRAE Building 676 file; all tables and Figs. 1-9 are produced.
  supplementary/  Scripts for the parts of the paper not in the main file: sensitivity table,
                  recursive 12-step experiment, prediction intervals, leakage audit, and Figs. 2-7 and 9.
  figure1/        Script that draws the architecture diagram (Fig. 1).
  figure_convergence/  Training-convergence figure (Fig. 8):
                  python make_fig_convergence.py path/to/data1_clean.csv

-----------------------------------------------------------------------------
1) MAIN PIPELINE (Google Colab)
-----------------------------------------------------------------------------
  Upload the contents of colab/ to Colab, then run in a cell:

      !pip -q install statsmodels xgboost
      !python CSVB_revision_colab.py

  LEAD1.0 is downloaded automatically from GitHub. Choose the parts to run in
  RUN = {"monthly": ..., "ashrae676": ..., "lead": ..., "expert": ...} at the end of the file.
  Runtime on Colab CPU: about 1.5-2.5 h in total.

  Afterwards (needs outputs/ and outputs_ashrae/):
      !python secondary_csvbx.py E      # CSVB-E (frozen variant) on the plant and on Building 676

  Then:   !python verify_final.py        # tie-aware AUC, causal gap filling, weight tuning,
                                         # building identifiers, manuscript numbers vs outputs
  Library versions are printed on the first line. Compare with colab/reference_outputs/.
  Small differences in SARIMA and the neural rows can come from different library versions.

-----------------------------------------------------------------------------
2) SUPPLEMENTARY SCRIPTS (run in Colab or locally, in the supplementary/ folder)
-----------------------------------------------------------------------------
      !pip -q install -r requirements.txt
      !for w in stat nn csvb_fixed csvb; do python run_forecast.py $w; done
      !python analyze_forecast.py
      !python run_sensitivity.py sens
      !python run_sensitivity.py rec
      !python run_anomaly.py
      !python leakage_and_intervals.py
      !python make_figures.py

  results/ already contains the outputs used in the paper, so make_figures.py can be run
  directly to redraw the figures without re-running the experiments.

-----------------------------------------------------------------------------
3) WHERE EACH MANUSCRIPT ITEM COMES FROM
-----------------------------------------------------------------------------
  Table II   (implementation)           DEFAULT_CFG in colab/CSVB_revision_colab.py
  Table III  (rolling-origin accuracy)  colab outputs/table1.csv
  Table IV   (DM/HLN, CI, Holm)         colab outputs/table2.csv
  Table V    (ablation, 5 seeds)        colab outputs/table3.csv
  Table VI   (sensitivity)              supplementary results/sensitivity.csv  (run_sensitivity.py sens)
  Table VII  (synthetic injection)      colab outputs/table6.csv
  Table VIII (fit time)                 printed by the monthly run ("Fit time per origin")
  Table IX   (ASHRAE 676)               colab outputs_ashrae/table7.csv, table7_tests.csv
  Table X    (ASHRAE injection)         colab outputs_ashrae/table7_anomaly.csv
  Table XI   (20 LEAD buildings)        colab outputs_lead/lead_pooled_tests.csv
  Table XII  (genuine labels)           colab outputs_lead/lead_anomaly_summary.csv
  Table XIII (CSVB-E confirmation)      colab outputs_lead/confirm_rmse_by_building.csv + run log
  CSVB-E on plant / Building 676        colab secondary_csvbx.py E
  Thresholds 0.80-0.95                  colab outputs/threshold_sensitivity.csv
  Prediction intervals, leakage audit   supplementary leakage_and_intervals.py
  Residual diagnostics                  printed by the monthly run ("Residual diagnostics")

  Fig. 1  figure1/make_fig1_architecture.py
  Fig. 2  figure1/make_fig2_ssa_spectrum.py (run in colab/)
          Fig. 5  fig_ablation_seeds.png      (supplementary)
  Fig. 3  fig_rolling_forecasts.png      Fig. 6  fig_anomaly_injection.png
  Fig. 4  fig_lambda_stability.png       Fig. 7  fig_weight_sensitivity.png  (supplementary)
  Fig. 8  figure_convergence/make_fig_convergence.py (needs your data1_clean.csv)
                                         Fig. 9  fig_recursive.png           (supplementary)

ADDITIONAL EXPERIMENTS (final revision)
  additional_experiments/: calendar normalization, three-expert weighting, prospective Jun-Nov 2026 months,
  54-configuration variational search, adaptive median/MAD anomaly calibration (Section VI-K, Tables XIV-XV).
  See additional_experiments/README.md.

CHANGES IN THIS VERSION (Dec 10)
  * Fig. 1 label corrected: the SSA pair {2,3} has a period of about four months (was labelled 'annual').
  * Added the one-cell Colab version (all experiments and all nine figures).

CHANGES (Dec 9)
  * Added the training-convergence figure (new Fig. 8); the recursive-forecast figure is now Fig. 9.
  * Corrected the mean best epoch in Table II to 59 (epochs run 119), as recorded in the per-origin output.

EARLIER CHANGES (Dec 7)
  * LEAD1.0 preprocessing made causal: missing hours are forward-filled (previously linearly
    interpolated, which used the next observed reading), and the 2% missing-data rule is applied
    to the full hourly calendar (previously absent rows were not counted). 102 buildings are eligible.
    Buildings used in the earlier run are excluded from the CSVB-X confirmation pool.
  * Under the pre-specified rule the development step now selects CSVB-E (ETS expert) instead of
    CSVB-T (mean rank 2.6 vs 2.7); CSVB-E is the confirmed variant.
  * The vectorised ROC-AUC used for the weight-sensitivity analysis now uses average ranks for ties
    (identical to sklearn). Results were unchanged because no ties occurred.
  * load_series() also reads the original export format ("Billing Month", "Energy Usage (kWh)").

DATA
  data1_clean.csv                    NOT INCLUDED (confidential industrial data).
  ASHRAE_building676_data1_clean.csv 366 daily totals, ASHRAE GEPIII Building 676 (public).
  LEAD1.0                            public, downloaded automatically.
