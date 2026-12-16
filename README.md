# RPTU pesticide runoff regression demo

**Preliminary experimental results. Scientific validation pending.**

This isolated university demonstration predicts normalized WINPRZM RFLX1 in kg/ha/day. The copied quarantined dataset is from the finalized Desktop dataset project. Its scientific flags and scenario anomaly metadata are retained. The demo reads saved simulator output and uses it as the reference for training and scoring.

## Dataset setup

The experimental snapshot is included in the repository's datasets folder. The demo reads these six files:

- experimental_ml_view.parquet
- experimental_dataset.parquet
- experimental_feature_registry.csv
- experimental_target_registry.csv
- experimental_scenario_metadata.csv
- proposed_split_manifest.csv

The repository includes source code, experimental data, trained demo models and evaluation outputs. The virtual environment can be rebuilt locally. The separate simulation project is at https://github.com/Shreyas963/RPTU-data-sets.

## VS Code PowerShell

Open the cloned repository in VS Code. Create an environment with Python 3.14 using `python -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

```powershell

.\.venv\Scripts\python.exe -B inspect_dataset.py
.\.venv\Scripts\python.exe -B train_models.py
.\.venv\Scripts\python.exe -B evaluate_models.py
.\.venv\Scripts\python.exe -B predict.py
```

On macOS ARM64, LightGBM also requires OpenMP:

```zsh
brew install python@3.14 libomp
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For inference, the repository includes the original saved demo bundles. Only load joblib or pickle artifacts from a trusted source.

## Design

- 45 related maize configurations span the same daily weather in 1990–1999. The original proposed scenario-grouped test arm contains four configurations. Validation holds out the upper median candidate level from each of four parameter families in the original training arm, without consulting the target. Train, validation and test contain 37, 4 and 4 configurations.
- The feature registry supplies 32 allowed weather, calendar, crop and application inputs. Same-day weather requires observations or forecasts. The raw date may locate a stored row. Model inputs use registry-approved calendar features.
- The target registry defines normalized RFLX1. Every daily row and genuine zero stays in the split. Train-only median imputation adds missingness indicators. Both estimators receive the same transformed feature matrix.
- The XGBoost and LightGBM scale trials compare 1 versus 1,000,000 using early stopping and validation RMSE in physical units. Model outputs are divided by the fitted multiplier. LightGBM uses the Tweedie objective with variance power 1.5. Evaluation records raw negatives and scores predictions after clipping at zero.
- High runoff means observed RFLX1 at or above the 95th percentile of positive training values. Bias is prediction minus reference. Cumulative error sums the daily rates across one-day intervals separately per configuration.
- Runtime includes shared preprocessing and the selected estimator fit. Prediction includes input transformation and batch scoring for all test rows. Model loading is excluded. Validation trial timings report each fit separately.
- A recurring unresolved 1990 OUT gas-diffusion anomaly is documented for these configurations. All records and source flags are retained. The shared weather, one maize baseline, fixed pesticide schedule and one-parameter design bound the interpretation. These scores supply no evidence of transfer to new crops, weather, soils, parameter interactions or field observations.

## Outputs

- `datasets` holds the original Parquet snapshots, registries, metadata and source validation evidence.
- `models` holds the three joblib bundles with training-fitted preprocessing.
- `results` holds validation trials, full model settings, test metrics and predictions, cumulative totals, split audit and feature importance CSVs.
- `graphs` holds presentation PNGs at 300 dpi.
- `PRESENTATION_GUIDE.md` provides the speaking sequence and reproducible examples.
