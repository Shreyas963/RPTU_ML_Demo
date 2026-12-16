# Activity 2 presentation guide

**Preliminary experimental results. Scientific validation pending.**

## Explain the data and evaluation

1. Show [the target distribution](graphs/01_target_distribution.png). We model daily pesticide carried in surface runoff by WINPRZM, normalized to kg/ha/day. Of 164,340 scenario-days, 153,241 (93.25%) have exactly zero RFLX1. A zero baseline is therefore essential.
2. Show [the split](graphs/02_partition_distribution.png). The original scenario-grouped design holds out four configurations. We reserved one complete configuration per parameter family from the proposed training arm for validation. Training used 37 configurations (135,124 rows), validation four (14,608 rows), and testing four (14,608 rows). Scenario IDs and effective simulator input hashes are disjoint. All partitions share the same 1990–1999 weather.
3. Explain that both models receive the same 32 registry inputs. They cover crop, crop calendar, observed daily and prior weather, and scheduled pesticide application. Training medians fill feature nulls, with indicators preserving missingness. The reference RFLX1, simulator outputs, identifiers and eligibility flags stay outside the input matrix.
4. Explain the algorithms. Random Forest trains independent trees on bootstrap samples and averages their predictions. XGBoost adds trees sequentially to reduce squared error. LightGBM is the third comparison and uses the Tweedie objective with variance power 1.5, suited to nonnegative sparse continuous targets. The estimators used seed 42. Random Forest used 100 trees, depth 15, minimum split size 5 and minimum leaf size 2. XGBoost used a 300-tree cap, depth 6, learning rate 0.05, row and feature subsampling at 0.8, histogram tree construction and a 20-round early-stopping window. LightGBM used 300 trees, 31 leaves, depth -1, learning rate 0.05, both subsampling rates at 0.8 and a 20-round early-stopping window.
5. Explain the scaling trial. Validation RMSE was 1.12882e-5 with native targets and 8.79723e-7 with targets multiplied by 1,000,000 for XGBoost. LightGBM validation RMSE was 1.90969e-6 natively and 1.10736e-6 after scaling. Random Forest validation RMSE was 6.23981e-7. Scaled XGBoost and LightGBM divide predictions by 1,000,000 before clipping and scoring. Scaling changes numerical magnitude and was compared only on validation RMSE.

## Present the held-out results

| Metric | Zero baseline | Random Forest | XGBoost | LightGBM Tweedie |
|---|---:|---:|---:|---:|
| Daily MAE | 6.57146e-6 | **4.90208e-8** | 1.37232e-7 | 9.25038e-8 |
| Daily MSE | 8.60995e-9 | **1.28555e-12** | 1.40668e-12 | 2.76355e-12 |
| Daily RMSE | 9.27898e-5 | **1.13382e-6** | 1.18604e-6 | 1.66239e-6 |
| R² | -0.00504089 | **0.99984994** | 0.99983580 | 0.99967741 |
| Nonzero MAE | 9.72603e-5 | **7.18751e-7** | 1.21635e-6 | 1.36869e-6 |
| Nonzero RMSE | 3.56974e-4 | **4.36191e-6** | 4.47329e-6 | 6.39544e-6 |
| Zero-day MAE | **0** | 4.90998e-10 | 5.90371e-8 | 2.91632e-11 |
| Zero-day RMSE | **0** | 5.22536e-9 | 2.42142e-7 | 4.37734e-10 |
| Zero days with positive predictions | **0** | 13,609 | 5,413 | 13,621 |
| Signed daily bias | -6.57146e-6 | **-1.36870e-8** | +3.38269e-8 | -3.75343e-8 |
| High-event MAE | 1.35061e-3 | 8.01146e-6 | **7.87347e-6** | 1.42187e-5 |
| High-event RMSE | 1.56598e-3 | **1.86619e-5** | 1.86727e-5 | 2.65361e-5 |
| High-event bias | -1.35061e-3 | **-3.35408e-6** | -3.85935e-6 | -1.00205e-5 |
| Cumulative scenario MAE (kg/ha) | 2.39990e-2 | **9.79748e-5** | 1.23536e-4 | 1.37075e-4 |
| Cumulative scenario RMSE (kg/ha) | 2.40009e-2 | **1.01685e-4** | 1.55601e-4 | 1.75481e-4 |
| Raw negatives on test | 0 | 0 | 8,254 | 0 |
| Selected estimator fit plus preprocessing (s) | 0 | 7.3207 | 1.1440 | 1.5356 |
| Prediction for 14,608 rows (s) | 0.000006 | 0.0423 | 0.0134 | 0.0337 |

- Daily error values are in kg/ha/day, MSE uses squared units, and R² is unitless. MAE averages absolute errors. Squaring gives larger misses more influence in MSE and RMSE. R² compares squared error against a constant test-mean reference. Bias averages signed error. Lower absolute bias is better.
- Random Forest led on overall, nonzero and cumulative errors. The zero baseline won both zero-day error measures. XGBoost produced fewer positive predictions on zero days than the forest, while the forest's positive values on zero days were typically very small.
- High runoff used the training positive 95th percentile, 0.0004201 kg/ha/day. The test set had 49 such rows. XGBoost led on high-event MAE, while Random Forest led on RMSE and absolute bias for those events. Both underpredicted on average for that subset.
- The minimum XGBoost raw test prediction was −3.45330e-6 kg/ha/day. Both pipelines score negative predictions as zero after counting raw negatives. Raw values are retained in the test CSV.
- Estimator-only fits took 21.49 s and 4.13 s respectively. The discarded native-scale XGBoost trial took another 1.98 s. Prediction times include preprocessing and exclude model loading.
- Use [daily error](graphs/05_mae_rmse.png), [event ranks](graphs/10_high_events.png) and [cumulative runoff](graphs/11_scenario_cumulative.png) to show how the metric changes the comparison. Predictive feature importance does not establish causal scientific sensitivity.

## Run the live demo

Use VS Code's PowerShell terminal. The saved model bundles contain their preprocessing, so the interactive demo starts without training or running WINPRZM.

```powershell
Set-Location "$env:USERPROFILE\Desktop\RPTU_ML_Demo"
.\.venv\Scripts\python.exe -B predict.py
```

Select a model with `1`, `2`, or `3`; use `4` for Random Forest versus XGBoost or `5` for all three. Select simulation `1` (maize with AMXDR = 92 cm), and enter a shortcut or its matching date. The app reads the actual weather, crop and application inputs from that date.

| Shortcut | Date | WINPRZM | Random Forest | XGBoost | LightGBM Tweedie |
|---|---|---:|---:|---:|---:|
| zero | 1990-03-19 | 0 | 0 | 4.22937e-7 | 3.30627e-9 |
| nonzero | 1998-05-23 | 3.012e-6 | 3.00371e-6 | 3.05603e-6 | 3.18996e-6 |
| high | 1994-03-09 | 0.003333 | 0.003332664 | 0.003331630 | 0.003304865 |

```powershell
.\.venv\Scripts\python.exe -B predict.py --model 3 --scenario 1 --date zero
.\.venv\Scripts\python.exe -B predict.py --model 3 --scenario 1 --date nonzero
.\.venv\Scripts\python.exe -B predict.py --model 3 --scenario 1 --date high
```

Close by explaining that the test configurations vary only one parameter at a time around the same maize baseline, with the same weather, soil, pesticide and schedule. The simulator reference is not field evidence. All quarantined eligibility flags and the unresolved recurring 1990 OUT gas-diffusion anomaly are retained. The demo supports only stored held-out configurations and dates.
