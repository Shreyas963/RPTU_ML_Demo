"""Calculate regression and scenario-total metrics in physical units."""
import numpy as np
from src.data_preprocessing import design_matrix

LABELS = {"zero": "Zero baseline", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM Tweedie"}


def predict(bundle, frame):
    inputs = bundle["preprocessing"].transform(design_matrix(frame, bundle["features"]))
    estimator = bundle["estimator"]
    if estimator.__class__.__module__.startswith("lightgbm"):
        import pandas as pd

        inputs = pd.DataFrame(inputs,
                              columns=bundle["preprocessing"].get_feature_names_out())
    raw = estimator.predict(inputs).astype(float) / bundle["target_multiplier"]
    return raw, raw.clip(min=0)


def metrics(y, prediction, raw, threshold):
    error = prediction - y
    nonzero = y != 0
    high = y >= threshold

    def mean(values):
        return float(np.mean(values)) if values.size else float("nan")

    mse = mean(error ** 2)
    variance = mean((y - y.mean()) ** 2)
    scores = {"mae": mean(abs(error)), "mse": mse, "rmse": mse ** 0.5,
              "r2": 1 - mse / variance if variance else float("nan"), "bias": mean(error),
              "negative_raw_predictions": int((raw < 0).sum()), "minimum_raw_prediction": raw.min(),
              "zero_positive_predictions": int((prediction[~nonzero] > 0).sum()),
              "high_event_count": int(high.sum()), "high_event_bias": mean(error[high])}
    for name, mask in [("nonzero", nonzero), ("zero", ~nonzero), ("high_event", high)]:
        scores[f"{name}_mae"] = mean(abs(error[mask]))
        scores[f"{name}_rmse"] = mean(error[mask] ** 2) ** 0.5
    return scores
