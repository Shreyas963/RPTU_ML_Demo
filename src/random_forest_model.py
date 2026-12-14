"""Random Forest averages independent bootstrapped regression trees."""
from sklearn.ensemble import RandomForestRegressor


def make_model(workers):
    return RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=5,
                                 min_samples_leaf=2, random_state=42, n_jobs=workers)
