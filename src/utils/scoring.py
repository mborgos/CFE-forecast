"""Scores of the point and quantile forecasts, and the tables that compare models over regions."""
import numpy as np
import pandas as pd
from utils import cfe_data
from utils.forecasting import NAIVE, Run
from utils.settings import DAY_LABELS, HORIZON_DAYS, INTERVAL, QUANTILES, to_local


def score(actual: np.ndarray, forecast: np.ndarray) -> pd.DataFrame:
    """MAE, RMSE and bias of each forecast day and of the whole window, in percentage points."""
    errors = (forecast - actual).reshape(len(actual), HORIZON_DAYS, 24)
    per_day = lambda f: [f(errors[:, k]) for k in range(HORIZON_DAYS)] + [f(errors)]
    return pd.DataFrame({"MAE": per_day(lambda x: np.abs(x).mean()),
                         "RMSE": per_day(lambda x: np.sqrt((x ** 2).mean())),
                         "bias": per_day(np.mean)}, index=DAY_LABELS).T

def score_quantiles(actual: np.ndarray, quantiles: np.ndarray) -> pd.DataFrame:
    """Pinball loss of each quantile, and coverage (%) and width (pp) of the lowest-to-highest
    interval, for each forecast day and the whole window."""
    a = actual.reshape(len(actual), HORIZON_DAYS, 24)
    q = quantiles.reshape(len(actual), HORIZON_DAYS, 24, len(QUANTILES))
    per_day = lambda x: [x[:, k].mean() for k in range(HORIZON_DAYS)] + [x.mean()]
    rows = {}
    for j, alpha in enumerate(QUANTILES):
        diff = a - q[..., j]
        rows[f"pinball q{alpha:g}"] = per_day(np.maximum(alpha * diff, (alpha - 1) * diff))
    lo, hi = q[..., 0], q[..., -1]
    rows[f"{INTERVAL}% coverage (%)"] = per_day(((a >= lo) & (a <= hi)) * 100.0)
    rows[f"{INTERVAL}% width"] = per_day(hi - lo)
    return pd.DataFrame(rows, index=DAY_LABELS).T

def score_runs(runs: dict[str, Run], models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Point scores of each model, and quantile scores of each model with quantiles (None if there is none), both
    by (region, model, metric)."""
    point = {r: pd.concat({m: score(run.inputs.actual, run.forecasts[m]) for m in models}, names=["model", "metric"])
             for r, run in runs.items()}
    quantile = {r: pd.concat({m: score_quantiles(run.inputs.actual, q) for m, q in run.quantiles.items()}, names=["model", "metric"])
                for r, run in runs.items() if run.quantiles}
    return pd.concat(point, names=["region"]), pd.concat(quantile, names=["region"]) if quantile else None

def quantile_summary(all_q: pd.DataFrame) -> pd.DataFrame:
    """all_q: score_quantiles by (region, model, metric). One row per region and their mean: for each model,
    over the 7-day window, the mean pinball loss of its quantiles and the coverage and width of its interval."""
    q = all_q["all"].unstack(["model", "metric"])
    models = list(all_q.index.get_level_values("model").unique())
    pinball = [f"pinball q{alpha:g}" for alpha in QUANTILES]
    table = pd.concat({"mean pinball (pp)": pd.DataFrame({m: q[m][pinball].mean(axis=1) for m in models}),
                       f"{INTERVAL}% coverage (%)": pd.DataFrame({m: q[(m, f"{INTERVAL}% coverage (%)")] for m in models}),
                       f"{INTERVAL}% width (pp)": pd.DataFrame({m: q[(m, f"{INTERVAL}% width")] for m in models})}, axis=1)
    table.loc["mean over regions"] = table.mean()
    return table

def error_by_hour_of_day(run: Run, models: list[str]) -> pd.DataFrame:
    """MAE (pp) by model (rows) and local hour of day of the target time, 0-23 (columns): every test
    forecast hour, all 7 forecast days together, on the region's clock (REGION_TZ)."""
    region, actual = run.inputs.region, run.inputs.actual
    hour = np.asarray(to_local(region, cfe_data.target_times(run.inputs.starts)).hour)
    table = pd.DataFrame({m: pd.Series(np.abs(run.forecasts[m] - actual).ravel()).groupby(hour).mean() for m in models}).T
    return table.rename_axis(index="model", columns="local hour")

def percent_change(mae, other):
    """mae against other in %; negative: mae is better."""
    return (mae / other - 1) * 100

def best_naive(all_mae: pd.DataFrame) -> pd.DataFrame:
    """MAE of the better naive baseline of each region and forecast day, from MAE by (region, model) and
    forecast day; "all" is the mean over the days, so the baseline can differ from day to day."""
    best = all_mae[all_mae.index.get_level_values("model").isin(list(NAIVE))].groupby(level="region").min()
    best["all"] = best[DAY_LABELS[:-1]].mean(axis=1)
    return best

def summary_table(all_mae: pd.DataFrame, models: list[str], learned: list[str], mean_cfe: dict[str, float]) -> pd.DataFrame:
    """One row per region: its mean %CFE, the MAE over the 7-day window of each model and of the best
    naive baseline, and each learned model against that baseline (%)."""
    summary = all_mae["all"].unstack("model")[models].rename_axis(columns=None)
    summary.insert(0, "mean %CFE", pd.Series(mean_cfe))
    summary["best naive"] = best_naive(all_mae)["all"]
    for name in learned:
        summary[f"{name} against best naive (%)"] = percent_change(summary[name], summary["best naive"])
    return summary
