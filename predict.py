"""Inspect a stored held-out scenario and infer its daily runoff."""
import argparse
import joblib
import pandas as pd
from src.data_preprocessing import DATA, FLAGS, KEYS, MODELS, NOTICE, TARGET, UNIT, load_data
from src.evaluation import LABELS, predict

OPTIONS = {"1": ["random_forest"], "2": ["xgboost"], "3": ["lightgbm"],
           "4": ["random_forest", "xgboost"], "5": ["random_forest", "xgboost", "lightgbm"]}


def scenario_label(row):
    return f"{row.modified_parameter} = {row.candidate_value:g} ({row.scenario_id})"


def choose(options, prompt):
    while True:
        value = input(prompt).strip()
        if value in options:
            return value
        print("Choose a listed option.")


def select_row(rows, event):
    if event == "zero":
        # Pick an illustrative rainy zero day when possible.
        return rows.loc[rows[TARGET].eq(0)].sort_values(["precipitation_mm", "date"],
                                                        ascending=[False, True]).head(1)
    if event == "nonzero":
        positives = rows.loc[rows[TARGET].gt(0)].sort_values([TARGET, "date"])
        return positives.iloc[len(positives) // 2:len(positives) // 2 + 1]
    if event == "high":
        return rows.sort_values([TARGET, "date"], ascending=[False, True]).head(1)
    return rows.loc[rows.date.eq(event)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=OPTIONS)
    parser.add_argument("--scenario", help="Held-out scenario ID or menu number")
    parser.add_argument("--date", help="ISO date or zero, nonzero, high")
    args = parser.parse_args()
    _, features, parts, meta = load_data()
    test = parts["test"]
    catalog = meta.loc[meta.scenario_id.isin(test.scenario_id)].sort_values(
        ["modified_parameter", "scenario_id"]).reset_index(drop=True)
    print("=" * 48)
    print("RPTU PESTICIDE RUNOFF PREDICTION")
    print(NOTICE)
    print("=" * 48)
    model = args.model
    if model is None:
        print("1. Random Forest\n2. XGBoost\n3. LightGBM Tweedie\n"
              "4. Compare Random Forest and XGBoost\n5. Compare all models")
        model = choose(OPTIONS, "Select model: ")
    scenarios = {str(i + 1): row.scenario_id for i, row in catalog.iterrows()}
    if args.scenario is None:
        for i, row in catalog.iterrows():
            print(f"{i + 1}. {scenario_label(row)}")
        scenario = scenarios[choose(scenarios, "Select test simulation: ")]
    else:
        scenario = scenarios.get(args.scenario, args.scenario)
        if scenario not in scenarios.values():
            parser.error("Choose a held-out simulation.")
    rows = test.loc[test.scenario_id.eq(scenario)]
    cfg = catalog.loc[catalog.scenario_id.eq(scenario)].iloc[0]
    calendar = pd.read_parquet(DATA / "experimental_dataset.parquet",
                               columns=KEYS + ["emergence_date"])
    calendar = calendar.loc[calendar.scenario_id.eq(scenario)]
    print("\n" + scenario_label(cfg))
    print(f"Crop: {cfg.crop_type} | Canopy coverage: {cfg.COVMAX:g}% | "
          f"Root depth: {cfg.AMXDR:g} cm | Canopy interception: {cfg.CINTCP:g} cm")
    dates = sorted(calendar.emergence_date.dropna().unique())
    print(f"Scheduled emergence dates in the archive: {', '.join(map(str, dates))}")
    print(f"Available dates: {rows.date.min()} through {rows.date.max()}")
    print("Date shortcuts: zero (rainiest zero), nonzero (median positive), high (largest event)")
    while True:
        selection = args.date or input("Enter prediction date or shortcut: ").strip().lower()
        chosen = select_row(rows, selection)
        if len(chosen) == 1:
            break
        if args.date:
            parser.error("No corresponding held-out row.")
        print("Choose an available ISO date or shortcut.")
    row = chosen.iloc[0]
    emergence = calendar.loc[calendar.date.eq(row.date), "emergence_date"].iloc[0]
    print(f"Selected date: {row.date} | Active-cycle emergence: "
          f"{emergence if pd.notna(emergence) else 'no assigned date on this row'}")
    print(f"Rainfall: {row.precipitation_mm:g} mm | Temperature: {row.temperature_c:g} C | "
          f"Rainfall over previous 7 days: {row.precip_previous_7d:g} mm")
    print(f"Scheduled growing period: {row.scheduled_growing_period} | "
          f"Scheduled application: {row.scheduled_application_kg_ha:g} kg/ha today | "
          f"Days since scheduled application: {row.days_since_scheduled_application}")
    print("----------- PREDICTION RESULTS ----------")
    inferred = {}
    for name in OPTIONS[model]:
        bundle = joblib.load(MODELS / f"{name}.joblib")
        if bundle["features"] != features:
            raise ValueError(f"{name} feature list mismatch")
        raw, value = predict(bundle, chosen)
        inferred[name] = value[0]
        print(f"{LABELS[name]} prediction: {value[0]:.10g}")
        if raw[0] < 0:
            print(f"  Raw prediction {raw[0]:.10g} clipped to zero")
    actual = row[TARGET]
    print(f"Reference WINPRZM output: {actual:.10g}")
    for name, value in inferred.items():
        print(f"{LABELS[name]} absolute error: {abs(value - actual):.10g}")
    print(f"Unit: {UNIT}")
    for flag in FLAGS:
        print(f"{flag}: {row[flag]}")
    print(f"Scenario anomaly flag: {cfg.anomaly_status}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nPrediction cancelled.")
