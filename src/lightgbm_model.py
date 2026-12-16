"""LightGBM fits a Tweedie objective for sparse, positive continuous targets."""
from lightgbm import LGBMRegressor


def make_model(workers):
    return LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5,
                         n_estimators=300, learning_rate=0.05, num_leaves=31,
                         max_depth=-1, subsample=0.8, colsample_bytree=0.8,
                         reg_lambda=1.0, random_state=42, n_jobs=workers,
                         verbosity=-1)
