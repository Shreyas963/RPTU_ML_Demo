# Activity 2 presentation guide

**Preliminary experimental results. Scientific validation pending.**

## Explain the data and evaluation

1. Show [the target distribution](graphs/01_target_distribution.png). We model daily pesticide carried in surface runoff by WINPRZM, normalized to kg/ha/day. Of 164,340 scenario-days, 153,241 (93.25%) have exactly zero RFLX1. A zero baseline is therefore essential.
2. Show [the split](graphs/02_partition_distribution.png). The original scenario-grouped design holds out four configurations. We reserved one complete configuration per parameter family from the proposed training arm for validation. Training used 37 configurations (135,124 rows), validation four (14,608 rows), and testing four (14,608 rows). Scenario IDs and effective simulator input hashes are disjoint. All partitions share the same 1990–1999 weather.
3. Explain that both models receive the same 32 registry inputs. They cover crop, crop calendar, observed daily and prior weather, and scheduled pesticide application. Training medians fill feature nulls, with indicators preserving missingness. The reference RFLX1, simulator outputs, identifiers and eligibility flags stay outside the input matrix.
4. Explain the algorithms. Random Forest trains independent trees on bootstrap samples and averages their predictions. XGBoost adds trees sequentially to reduce squared error. Both used six CPU workers and seed 42. Random Forest used 100 trees, depth 15, minimum split size 5 and minimum leaf size 2. XGBoost used a 300-tree cap, depth 6, learning rate 0.05, row and feature subsampling at 0.8, histogram tree construction and a 20-round early-stopping window. The selected fit uses 296 rounds (best index 295). It reached the 300-round cap before the stopping window elapsed.
5. Explain the scaling trial. Validation RMSE was 1.12882e-5 with native targets and 8.79723e-7 with targets multiplied by 1,000,000. Random Forest validation RMSE was 6.24119e-7. The scaled XGBoost model divides predictions by 1,000,000 before clipping and scoring. Scaling changes the numerical magnitude used by tree fitting and regularization. The experiment measures its practical effect on this dataset.

## Present the held-out results

| Metric | Zero baseline | Random Forest | XGBoost |
|---|---:|---:|---:|
| Daily MAE | 6.57146e-6 | **4.91890e-8** | 1.30450e-7 |
| Daily MSE | 8.60995e-9 | **1.28626e-12** | 1.58089e-12 |
| Daily RMSE | 9.27898e-5 | **1.13413e-6** | 1.25734e-6 |
| R² | -0.00504089 | **0.99984985** | 0.99981546 |
| Nonzero MAE | 9.72603e-5 | **7.21242e-7** | 1.14438e-6 |
| Nonzero RMSE | 3.56974e-4 | **4.36312e-6** | 4.76380e-6 |
| Zero-day MAE | **0** | 4.90998e-10 | 5.69791e-8 |
| Zero-day RMSE | **0** | 5.22536e-9 | 2.25879e-7 |
| Zero days with positive predictions | **0** | 13,609 | 5,996 |
| Signed daily bias | -6.57146e-6 | **-1.37215e-8** | +3.38792e-8 |
| High-event MAE | 1.35061e-3 | 8.04677e-6 | **7.97306e-6** |
| High-event RMSE | 1.56598e-3 | **1.86681e-5** | 2.01493e-5 |
| High-event bias | -1.35061e-3 | **-3.35587e-6** | -3.43334e-6 |
| Cumulative scenario MAE (kg/ha) | 2.39990e-2 | **9.81007e-5** | 1.26295e-4 |
| Cumulative scenario RMSE (kg/ha) | 2.40009e-2 | **1.01831e-4** | 1.58905e-4 |
| Raw negatives on test | 0 | 0 | 7,664 |
| Selected estimator fit plus preprocessing (s) | 0 | 22.0742 | 4.7187 |
| Prediction for 14,608 rows (s) | 0.000024 | 0.1904 | 0.0625 |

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

Select both models with `3`, select simulation `1` (maize with AMXDR = 92 cm), and enter a shortcut or its matching date. The app reads the actual weather, crop and application inputs from that date.

| Shortcut | Date | WINPRZM | Random Forest | XGBoost |
|---|---|---:|---:|---:|
| zero | 1990-03-19 | 0 | 0 | 4.22937e-7 |
| nonzero | 1998-05-23 | 3.012e-6 | 3.00371e-6 | 3.05603e-6 |
| high | 1994-03-09 | 0.003333 | 0.003332664 | 0.003331630 |

```powershell
.\.venv\Scripts\python.exe -B predict.py --model 3 --scenario 1 --date zero
.\.venv\Scripts\python.exe -B predict.py --model 3 --scenario 1 --date nonzero
.\.venv\Scripts\python.exe -B predict.py --model 3 --scenario 1 --date high
```

Close by explaining that the test configurations vary only one parameter at a time around the same maize baseline, with the same weather, soil, pesticide and schedule. The simulator reference is not field evidence. All quarantined eligibility flags and the unresolved recurring 1990 OUT gas-diffusion anomaly are retained. The demo supports only stored held-out configurations and dates.
