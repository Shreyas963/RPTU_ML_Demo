"""Load the immutable experimental snapshot and verify its grouped split."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, RESULTS, GRAPHS = (ROOT / p for p in ("datasets", "models", "results", "graphs"))
TARGET = "RFLX1"
UNIT = "kg/ha/day"
KEYS = ["scenario_id", "date"]
FLAGS = ["technical_validation_status", "scientific_eligibility_status", "training_eligibility"]
NOTICE = "Preliminary experimental results | Scientific validation pending"


def load_data():
    data = pd.read_parquet(DATA / "experimental_ml_view.parquet")
    registry = pd.read_csv(DATA / "experimental_feature_registry.csv")
    targets = pd.read_csv(DATA / "experimental_target_registry.csv")
    meta = pd.read_csv(DATA / "experimental_scenario_metadata.csv")
    manifest = pd.read_csv(DATA / "proposed_split_manifest.csv")
    default = registry.loc[registry.recommended_usage.eq("DEFAULT_INPUT")]
    features = default.name.tolist()
    allowed = {"Known before prediction", "Past weather only",
               "Same-day observation or forecast required"}
    if (len(set(features)) != 32 or len(features) != 32 or not set(features) <= set(data)
            or set(features) & set([*targets.name, *KEYS, *FLAGS, "baseline_id", "calendar_year"])
            or not set(default.prediction_time_availability) <= allowed
            or default.leakage_risk.str.contains("simulator|group/split", case=False).any()):
        raise ValueError("Feature leakage audit failed")
    target = targets.loc[targets.name.eq(TARGET)]
    if len(target) != 1 or target.unit.iloc[0] != UNIT or target.recommended_usage.iloc[0] != "TARGET_ONLY":
        raise ValueError("Target registry mismatch")
    if data[KEYS].isna().any().any() or data.duplicated(KEYS).any() or not np.isfinite(data[TARGET]).all():
        raise ValueError("Invalid daily keys or target")
    if set(meta.scenario_id) != set(data.scenario_id) or meta.scenario_id.duplicated().any():
        raise ValueError("Incomplete scenario metadata")
    blocks = manifest.loc[manifest.design.eq("SCENARIO_GROUPED")]
    keys = ["scenario_id", "calendar_year"]
    coverage = data[keys].drop_duplicates().merge(blocks[keys], how="outer", on=keys,
                                                  validate="one_to_one", indicator=True)
    if (not coverage._merge.eq("both").all() or set(blocks.partition) != {"train", "test"}
            or blocks.groupby("scenario_id").partition.nunique().ne(1).any()):
        raise ValueError("Scenario manifest mismatch")
    groups = blocks.drop_duplicates("scenario_id").set_index("scenario_id").partition.copy()
    # Reserve the upper median candidate level of each varied parameter, from training only.
    candidates = meta.loc[meta.scenario_id.map(groups).eq("train") & meta.modified_parameter.notna()]
    for _, family in candidates.sort_values(["candidate_value", "scenario_id"]).groupby("modified_parameter"):
        groups.loc[family.iloc[len(family) // 2].scenario_id] = "validation"
    data["partition"] = data.scenario_id.map(groups)
    partitions = {name: data.loc[data.partition.eq(name)].copy()
                  for name in ("train", "validation", "test")}
    if sum(map(len, partitions.values())) != len(data) or any(p.empty for p in partitions.values()):
        raise ValueError("Incomplete split")
    if data.groupby("scenario_id").partition.nunique().ne(1).any():
        raise ValueError("Scenario overlap")
    if meta.groupby("effective_inp_sha256").scenario_id.apply(lambda ids: ids.map(groups).nunique()).gt(1).any():
        raise ValueError("Simulator input hash overlap")
    return data, features, partitions, meta


def design_matrix(frame, features):
    return frame.loc[:, features].astype("float64")


def fit_preprocessing(train, features):
    # Median imputation uses training data alone. Indicators retain meaningful null patterns.
    return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                              keep_empty_features=True))]).fit(design_matrix(train, features))


def describe(data, features):
    print(NOTICE)
    print(f"{len(data):,} rows, {len(data.columns)-1} snapshot columns, {len(features)} inputs")
    print("Selected inputs:", ", ".join(features))
    y = data[TARGET]
    print(f"{TARGET} ({UNIT}): {y.eq(0).sum():,} zeros ({y.eq(0).mean():.2%}), "
          f"{y.ne(0).sum():,} nonzeros, {y.lt(0).sum():,} negatives")
    print(y.describe().to_string(float_format=lambda value: f"{value:.8g}"))
    print(data.groupby("partition").agg(rows=(TARGET, "size"), scenarios=("scenario_id", "nunique"),
                                        nonzero=(TARGET, lambda y: y.ne(0).sum())).to_string())
    print(data[FLAGS].value_counts().to_string())
