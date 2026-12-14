"""Reload the saved models and evaluate all held-out scenario-days."""
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from src.data_preprocessing import FLAGS, KEYS, MODELS, NOTICE, RESULTS, TARGET, load_data
from src.evaluation import LABELS, metrics, predict
from src.visualization import make_graphs


def main():
    data, features, parts, meta = load_data()
    train, test = parts["train"], parts["test"]
    threshold = train.loc[train[TARGET].gt(0), TARGET].quantile(0.95)
    y = test[TARGET].to_numpy()
    predictions = test[KEYS + FLAGS + [TARGET]].copy()
    predictions["high_event"] = y >= threshold
    rows, totals, importance = [], [], {}
    for name in LABELS:
        if name == "zero":
            started = perf_counter()
            raw = prediction = np.zeros_like(y)
            seconds = perf_counter() - started
            fit_seconds = preprocessing_seconds = 0.0
        else:
            bundle = joblib.load(MODELS / f"{name}.joblib")
            if bundle["features"] != features:
                raise ValueError(f"{name} feature list mismatch")
            started = perf_counter()
            raw, prediction = predict(bundle, test)
            seconds = perf_counter() - started
            fit_seconds = bundle["fit_seconds"]
            preprocessing_seconds = bundle["preprocessing_seconds"]
            importance[name] = pd.Series(bundle["estimator"].feature_importances_,
                                          index=bundle["preprocessing"].get_feature_names_out())
            importance[name].sort_values(ascending=False).rename("importance").to_csv(
                RESULTS / f"{name}_feature_importance.csv", index_label="feature")
        predictions[name] = prediction
        predictions[f"{name}_raw"] = raw
        predictions[f"{name}_error"] = prediction - y
        cumulative = predictions.groupby("scenario_id")[[TARGET, name]].sum().reset_index()
        cumulative.columns = ["scenario_id", "actual_kg_ha", "predicted_kg_ha"]
        cumulative["error_kg_ha"] = cumulative.predicted_kg_ha - cumulative.actual_kg_ha
        cumulative["absolute_error_kg_ha"] = cumulative.error_kg_ha.abs()
        cumulative["model"] = name
        totals.append(cumulative)
        rows.append(dict(model=name, **metrics(y, prediction, raw, threshold),
                         cumulative_scenario_mae_kg_ha=cumulative.absolute_error_kg_ha.mean(),
                         cumulative_scenario_rmse_kg_ha=np.sqrt((cumulative.error_kg_ha ** 2).mean()),
                         fit_seconds=fit_seconds, preprocessing_seconds=preprocessing_seconds,
                         training_seconds=fit_seconds + preprocessing_seconds,
                         prediction_seconds=seconds, high_event_threshold=threshold))
    comparison = pd.DataFrame(rows).set_index("model")
    cumulative = pd.concat(totals, ignore_index=True)
    comparison.to_csv(RESULTS / "test_metrics.csv")
    predictions.to_csv(RESULTS / "test_predictions.csv", index=False)
    cumulative.to_csv(RESULTS / "scenario_cumulative.csv", index=False)
    data[["scenario_id", "partition"]].drop_duplicates().merge(
        meta[["scenario_id", "modified_parameter", "candidate_value", "anomaly_status"]],
        on="scenario_id", validate="one_to_one").to_csv(RESULTS / "split_audit.csv", index=False)
    print(NOTICE)
    print("Daily errors in kg/ha/day, MSE squared, cumulative errors in kg/ha")
    table = comparison.drop(columns="high_event_threshold").T.rename(columns=LABELS)
    print(table.to_string(float_format=lambda value: f"{value:.8g}"))
    print(f"High-event threshold (training positive P95): {threshold:.8g} kg/ha/day")
    print("Raw negatives are counted separately and clipped to zero for scoring.")
    make_graphs(data, predictions, comparison, cumulative, importance)


if __name__ == "__main__":
    main()
