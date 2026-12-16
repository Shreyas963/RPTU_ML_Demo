"""Generate 300 dpi figures from the held-out results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.data_preprocessing import GRAPHS, NOTICE, TARGET, UNIT
from src.evaluation import LABELS

COLORS = ["#78838d", "#007f79", "#bf571d", "#6c4c9a"]
DAILY = f"RFLX1 ({UNIT})"


def save(fig, filename, title):
    fig.suptitle(title, x=0.09, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.09, 0.015, NOTICE, fontsize=9, color="#51606a")
    fig.tight_layout(rect=(0.045, 0.06, 0.99, 0.92))
    fig.savefig(GRAPHS / f"{filename}.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_graphs(data, predictions, scores, cumulative, importance):
    GRAPHS.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.22,
                         "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    y = data[TARGET]
    axes[0].bar(["Zero", "Positive"], [y.eq(0).sum(), y.gt(0).sum()], color=COLORS[:2])
    axes[0].set_ylabel("Scenario-days")
    positive = y[y.gt(0)]
    axes[1].hist(positive, bins=np.geomspace(positive.min(), positive.max(), 35), color=COLORS[1])
    axes[1].set(xscale="log", xlabel=DAILY, ylabel="Positive scenario-days")
    save(fig, "01_target_distribution", "Daily runoff distribution")

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    groups = ["train", "validation", "test"]
    counts = data.assign(positive=y.gt(0)).groupby(["partition", "positive"]).size().unstack()
    counts = counts.reindex(groups).rename(columns={False: "Zero", True: "Positive"})
    counts.plot.bar(stacked=True, color=COLORS[:2], rot=0, ax=ax)
    for position, name in enumerate(groups):
        count = data.loc[data.partition.eq(name), "scenario_id"].nunique()
        ax.text(position, counts.loc[name].sum(), f"{count} configs", ha="center", va="bottom")
    ax.set_ylim(0, 1.15 * counts.sum(axis=1).max())
    ax.set(xlabel="", ylabel="Scenario-days")
    save(fig, "02_partition_distribution", "Scenario-grouped split")

    limit = predictions[[TARGET, "random_forest", "xgboost", "lightgbm"]].max().max() * 1.05
    for index, name in enumerate(("random_forest", "xgboost"), start=1):
        fig, ax = plt.subplots(figsize=(7, 5.2))
        points = ax.hexbin(predictions[TARGET], predictions[name], gridsize=55, mincnt=1,
                           bins="log", cmap="viridis")
        ax.plot([0, limit], [0, limit], "--", color="#6d4543", label="1:1 line")
        ax.legend()
        ax.set(xlim=(-limit*0.015, limit), ylim=(-limit*0.015, limit),
               xlabel=f"WINPRZM {DAILY}", ylabel=f"Predicted {DAILY}")
        fig.colorbar(points, ax=ax, label="Scenario-days (log scale)")
        save(fig, f"0{index + 2}_{name}_actual_vs_predicted", f"{LABELS[name]} actual vs predicted")

        fig, ax = plt.subplots(figsize=(9.4, 6.3))
        importance[name].nlargest(12).sort_values().plot.barh(ax=ax, color=COLORS[index])
        ax.set_xlabel("Normalized split gain" if name == "xgboost" else "Normalized impurity reduction")
        ax.text(0.99, 0.02, "Predictive importance does not establish causal sensitivity.",
                transform=ax.transAxes, ha="right", fontsize=9)
        save(fig, f"0{index + 6}_{name}_importance", f"{LABELS[name]} feature importance")

    name = "lightgbm"
    fig, ax = plt.subplots(figsize=(7, 5.2))
    points = ax.hexbin(predictions[TARGET], predictions[name], gridsize=55, mincnt=1,
                       bins="log", cmap="viridis")
    ax.plot([0, limit], [0, limit], "--", color="#6d4543", label="1:1 line")
    ax.legend()
    ax.set(xlim=(-limit*0.015, limit), ylim=(-limit*0.015, limit),
           xlabel=f"WINPRZM {DAILY}", ylabel=f"Predicted {DAILY}")
    fig.colorbar(points, ax=ax, label="Scenario-days (log scale)")
    save(fig, "13_lightgbm_actual_vs_predicted", f"{LABELS[name]} actual vs predicted")

    fig, ax = plt.subplots(figsize=(9.4, 6.3))
    importance[name].nlargest(12).sort_values().plot.barh(ax=ax, color=COLORS[3])
    ax.set_xlabel("Normalized split gain")
    ax.text(0.99, 0.02, "Predictive importance does not establish causal sensitivity.",
            transform=ax.transAxes, ha="right", fontsize=9)
    save(fig, "14_lightgbm_importance", f"{LABELS[name]} feature importance")

    for key, columns, labels, units, title in [
        ("05_mae_rmse", ["mae", "rmse"], ["MAE", "RMSE"], UNIT, "Held-out daily error"),
        ("06_r2", ["r2"], ["R²"], "Unitless", "Held-out R²"),
        ("12_runtime", ["training_seconds", "prediction_seconds"], ["Training", "Prediction"],
         "Seconds (symmetric log scale)", "Model runtime"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        chart = scores[columns].T.rename(columns=LABELS)
        chart.index = labels
        chart.plot.bar(ax=ax, color=COLORS, rot=0)
        ax.set_ylabel(units)
        if key == "12_runtime":
            ax.set_yscale("symlog", linthresh=0.0001)
        save(fig, key, title)

    peak = predictions.loc[predictions[TARGET].idxmax()]
    series = predictions.loc[predictions.scenario_id.eq(peak.scenario_id)].copy()
    series["date"] = pd.to_datetime(series.date)
    near = series.date.sub(pd.Timestamp(peak.date)).abs().le(pd.Timedelta(days=60))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(series.loc[near, "date"], series.loc[near, TARGET], color="#243746", label="WINPRZM")
    for index, name in enumerate(("random_forest", "xgboost"), start=1):
        ax.plot(series.loc[near, "date"], series.loc[near, name], color=COLORS[index],
                linestyle="--", label=LABELS[name])
    ax.plot(series.loc[near, "date"], series.loc[near, "lightgbm"], color=COLORS[3],
            linestyle="--", label=LABELS["lightgbm"])
    ax.set_ylabel(DAILY)
    ax.legend()
    fig.autofmt_xdate()
    save(fig, "09_daily_timeseries", "Daily runoff around the largest held-out event")

    events = predictions.loc[predictions.high_event].sort_values(TARGET)
    ranks = np.arange(1, len(events) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(ranks, events[TARGET], color="#243746", label="WINPRZM")
    for index, name in enumerate(LABELS):
        ax.scatter(ranks, events[name], s=15, alpha=0.73, color=COLORS[index], label=LABELS[name])
    ax.set(xlabel="Held-out event rank (ascending WINPRZM runoff)", ylabel=DAILY)
    ax.legend()
    save(fig, "10_high_events", "High runoff on the held-out configurations")

    totals = cumulative.pivot(index="scenario_id", columns="model", values="predicted_kg_ha")
    totals["WINPRZM"] = cumulative.loc[cumulative.model.eq("zero")].set_index("scenario_id").actual_kg_ha
    fig, ax = plt.subplots(figsize=(9, 4.8))
    totals = totals[["WINPRZM", *LABELS]].rename(columns=LABELS)
    totals.index = [name[-8:] for name in totals.index]
    totals.plot.bar(ax=ax, color=["#243746", *COLORS], rot=0)
    ax.set(xlabel="Scenario ID suffix", ylabel="Cumulative RFLX1 (kg/ha)")
    save(fig, "11_scenario_cumulative", "Ten-year runoff by held-out configuration")
