"""XGBoost adds trees sequentially to reduce the current ensemble's loss."""
from xgboost import XGBRegressor


def make_model(workers):
    # Validation RMSE controls early stopping. Test rows never enter eval_set.
    return XGBRegressor(objective="reg:squarederror", n_estimators=300, max_depth=6,
                        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", device="cpu", eval_metric="rmse",
                        early_stopping_rounds=20, random_state=42, n_jobs=workers,
                        importance_type="gain")
