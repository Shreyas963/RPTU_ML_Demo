"""Fit shared preprocessing and select the XGBoost scale on validation only."""
import json
import os
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from src.data_preprocessing import MODELS, RESULTS, TARGET, design_matrix, fit_preprocessing, load_data
from src.lightgbm_model import make_model as make_lightgbm
from src.random_forest_model import make_model as make_forest
from src.xgboost_model import make_model as make_xgboost


def main():
    _, features, partitions, _ = load_data()
    train, validation = (partitions[name] for name in ("train", "validation"))
    workers = min(6, os.cpu_count() or 1)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    started = perf_counter()
    preprocessing = fit_preprocessing(train, features)
    x_train = preprocessing.transform(design_matrix(train, features))
    preprocessing_seconds = perf_counter() - started
    x_val = preprocessing.transform(design_matrix(validation, features))
    y_train, y_val = train[TARGET].to_numpy(), validation[TARGET].to_numpy()
    lgb_feature_names = preprocessing.get_feature_names_out()
    x_train_lgb = pd.DataFrame(x_train, columns=lgb_feature_names)
    x_val_lgb = pd.DataFrame(x_val, columns=lgb_feature_names)
    trials, selected = [], {}
    for name, scale, model in [
        ("random_forest", 1.0, make_forest(workers)),
        ("xgboost", 1.0, make_xgboost(workers)),
        ("xgboost", 1e6, make_xgboost(workers)),
        ("lightgbm", 1.0, make_lightgbm(workers)),
        ("lightgbm", 1e6, make_lightgbm(workers)),
    ]:
        print(f"Fitting {name}, target multiplier {scale:g}", flush=True)
        started = perf_counter()
        if name == "xgboost":
            model.fit(x_train, y_train * scale, eval_set=[(x_val, y_val * scale)], verbose=False)
        elif name == "lightgbm":
            from lightgbm import early_stopping

            model.fit(x_train_lgb, y_train * scale,
                      eval_set=[(x_val_lgb, y_val * scale)],
                      callbacks=[early_stopping(20, verbose=False)])
        else:
            model.fit(x_train, y_train)
        fit_seconds = perf_counter() - started
        if name == "lightgbm":
            raw = model.predict(x_val_lgb).astype(float) / scale
        else:
            raw = model.predict(x_val).astype(float) / scale
        prediction = raw.clip(min=0)
        error = prediction - y_val
        trial = {"model": name, "target_multiplier": scale,
                 "validation_mae": float(np.mean(abs(error))),
                 "validation_rmse": float(np.sqrt(np.mean(error ** 2))),
                 "validation_negative_raw": int((raw < 0).sum()),
                 "preprocessing_seconds": preprocessing_seconds, "fit_seconds": fit_seconds,
                 "best_iteration_zero_based": getattr(model, "best_iteration",
                                                       getattr(model, "_best_iteration", None)),
                 "best_iteration": getattr(model, "best_iteration_", None)}
        trials.append(trial)
        if name not in selected or trial["validation_rmse"] < selected[name]["validation_rmse"]:
            selected[name] = dict(trial, estimator=model, preprocessing=preprocessing,
                                  features=features, params=model.get_params())
    for name, bundle in selected.items():
        joblib.dump(bundle, MODELS / f"{name}.joblib", compress=3)
    pd.DataFrame(trials).to_csv(RESULTS / "validation_trials.csv", index=False)
    summary = {name: {k: v for k, v in bundle.items()
                      if k not in {"estimator", "preprocessing"}} for name, bundle in selected.items()}
    (RESULTS / "model_settings.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(trials).to_string(index=False))


if __name__ == "__main__":
    main()
