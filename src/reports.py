"""The tables printed in the terminal, one report per kind of run, and the CSV files."""
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import utils
from utils import (CHRONOS, CHRONOS_7D, CHRONOS_SMALL, CHRONOS_WX, INTERVAL, LGB, LGB_WX, NAIVE, SPECIAL_REGION, WEATHER, XGB,
                   XGB_WX, percent_change, save_table, show)

@dataclass
class Results:
    """Everything the tables are made from."""
    new_models: list[str]               # the models that were run now
    saved_models: list[str]             # the models they are compared with, from the saved forecasts of other groups
    scores: pd.DataFrame                # point scores by (region, model, metric)
    quantile_scores: pd.DataFrame | None    # the same for the quantile forecasts
    mean_cfe: dict[str, float]          # mean actual %CFE of each region
    details: pd.DataFrame | None        # Prediction.details of SPECIAL_REGION

    def __post_init__(self):
        self.learned = self.saved_models + self.new_models          # every model but the naive ones
        self.models = NAIVE + self.learned
        self.regions = list(self.mean_cfe)
        self.mae = self.scores.xs("MAE", level="metric")            # (region, model) x forecast day
        self.best_naive = utils.best_naive(self.mae)

    def mae_of(self, model: str) -> pd.DataFrame:
        """MAE by region and forecast day of a model, or of "best naive", the better naive model of each day."""
        return self.best_naive if model == "best naive" else self.mae.xs(model, level="model")

    def change(self, model: str, other: str) -> pd.DataFrame:
        """MAE of model against other in %, by region and forecast day; negative: model is better."""
        return percent_change(self.mae_of(model), self.mae_of(other))

    def summary(self, learned: list[str]) -> pd.DataFrame:
        return utils.summary_table(self.mae, self.models, learned, self.mean_cfe)


# --- Parts that several reports share -----------------------------------------------------------
def show_special_scores(r: Results):
    by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], r.models], names=["metric", "model"])
    show(f"{SPECIAL_REGION}: scores by forecast day (pp)", r.scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric))

def show_special_quantiles(r: Results):
    if r.quantile_scores is not None:
        show(f"{SPECIAL_REGION}: quantile forecasts, pinball loss (pp) and interval", r.quantile_scores.loc[SPECIAL_REGION])

def show_quantile_summary(r: Results):
    if r.quantile_scores is not None:
        show(f"All regions: quantile forecasts over the 7-day window (target coverage {INTERVAL}%)",
             utils.quantile_summary(r.quantile_scores))

# The next three take tables by region and forecast day, such as Results.change, under the name each should have in the result

def special_by_day(tables: dict) -> pd.DataFrame:
    """SPECIAL_REGION's row of each table: one row per table, by forecast day."""
    return pd.DataFrame({name: table.loc[SPECIAL_REGION] for name, table in tables.items()}).T

def mean_by_day(tables: dict) -> pd.DataFrame:
    """The mean over regions of each table: one row per table, by forecast day."""
    return pd.DataFrame({name: table.mean() for name, table in tables.items()}).T

def over_window(tables: dict) -> pd.DataFrame:
    """The whole 7-day window of each table: one column per table, by region."""
    return pd.DataFrame({name: table["all"] for name, table in tables.items()})

def with_mean_and_median(table: pd.DataFrame) -> pd.DataFrame:
    """table with the mean and the median over its rows, the regions, added."""
    return pd.concat([table, pd.DataFrame({"mean over regions": table.mean(), "median over regions": table.median()}).T])


# --- The reports --------------------------------------------------------------------------------
def report_lags(r: Results):
    """XGBoost or LightGBM on lags only."""
    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        against = {"best naive, MAE (pp)": r.best_naive}
        for name in r.learned:
            against[f"{name}, MAE (pp)"] = r.mae_of(name)
            against[f"{name} against best naive (%)"] = r.change(name, "best naive")
        show(f"{SPECIAL_REGION}: learned models against the best naive baseline", special_by_day(against))
        show_special_quantiles(r)

    show("All regions: MAE over the 7-day window (pp)", r.summary(r.learned))
    for name in r.learned:
        show(f"All regions: {name} against best naive by forecast day (%)", r.change(name, "best naive"), decimals=1)
    show("All regions: MAE by forecast day (pp)", r.mae)
    show_quantile_summary(r)

def report_weather(r: Results):
    """XGBoost, LightGBM or TFT without and with the weather."""
    with_weather = [m for m in r.new_models if m.endswith(WEATHER)]
    pairs = [(m, m.removesuffix(WEATHER)) for m in with_weather]
    pairs += [(m, saved) for m in with_weather for saved in r.saved_models if saved.endswith(WEATHER)]
    change = {f"{a} against {b} (%)": r.change(a, b) for a, b in pairs}
    if SPECIAL_REGION in r.regions:
        if r.details is not None:
            show(f"{SPECIAL_REGION}: features of the model with the weather, share of the total gain (%)", r.details, decimals=1)
        show_special_scores(r)
        show(f"{SPECIAL_REGION}: weather against lags only",
             special_by_day({f"{m}, MAE (pp)": r.mae_of(m) for m in ["best naive"] + r.learned} | change))
        show_special_quantiles(r)

    show("All regions: MAE over the 7-day window (pp)", r.summary(r.learned))
    show("All regions: MAE over the 7-day window (%, negative: the first model is better)",
         with_mean_and_median(over_window(change)), decimals=1)
    show("All regions: MAE by forecast day, mean over regions (%, negative: the first model is better)", mean_by_day(change), decimals=1)
    for m in with_weather:
        table = r.change(m, m.removesuffix(WEATHER))
        show(f"All regions: {m} against {m.removesuffix(WEATHER)} by forecast day (%)", with_mean_and_median(table), decimals=1)
    show("All regions: MAE by forecast day (pp)", r.mae)
    show_quantile_summary(r)

def report_chronos(r: Results):
    assert r.quantile_scores is not None
    chronos = [CHRONOS, CHRONOS_SMALL, CHRONOS_7D]
    summary = r.summary([])

    # Each Chronos model is compared, per region and forecast day, with the best naive model of each day, each
    # learned model, and the region's best baseline over the whole window. That last one is picked on the test
    # scores, which favours the baselines.
    best_name = summary[NAIVE + r.saved_models].idxmin(axis=1)
    comparators = {m: r.mae_of(m) for m in ["best naive"] + r.saved_models}
    comparators["best baseline"] = pd.DataFrame({region: r.mae.loc[(region, best_name[region])] for region in r.regions}).T
    change = {(c, name): percent_change(r.mae_of(c), other) for c in chronos for name, other in comparators.items()}

    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        table = special_by_day({key: c for key, c in change.items() if key[1] != "best baseline"})
        show(f"{SPECIAL_REGION}: each Chronos model against each baseline, MAE by forecast day (%, negative: Chronos is better)",
             table.rename_axis(["model", "against"]), decimals=1)
        show_special_quantiles(r)

    summary["best baseline"] = best_name
    show("All regions: MAE over the 7-day window (pp)", summary)

    window = over_window({(name, c): change[(c, name)] for name in ("best naive", "best baseline") for c in chronos})
    show("All regions: Chronos against the best naive and the best baseline of each region, MAE over the 7-day window "
         "(%, negative: Chronos is better)", with_mean_and_median(window), decimals=1)

    overall = over_window(change)
    mean, wins = overall.mean().unstack(), (overall < 0).sum().unstack()
    show(f"All regions: each Chronos model against each baseline, MAE over the 7-day window, mean over regions (%) "
         f"[regions where Chronos is better, of {len(r.regions)}]",
         pd.DataFrame({n: [f"{mean.loc[c, n]:+.1f} [{wins.loc[c, n]}]" for c in chronos] for n in comparators}, index=chronos))
    show("All regions: each Chronos model against the best baseline of each region, MAE by forecast day, mean over regions (%)",
         mean_by_day({c: change[(c, "best baseline")] for c in chronos}), decimals=1)
    show_quantile_summary(r)

# Pairs compared on MAE by report_chronos_weather. "best naive": the better naive model of each day.
CHRONOS_WEATHER_PAIRS = [(CHRONOS_WX, CHRONOS), (XGB_WX, XGB), (LGB_WX, LGB), (CHRONOS_WX, XGB_WX), (CHRONOS_WX, LGB_WX),
                         (CHRONOS, XGB), (CHRONOS, LGB), (CHRONOS_WX, "best naive")]

def report_chronos_weather(r: Results):
    assert r.quantile_scores is not None
    available = r.models + ["best naive"]
    change = {f"{a} against {b}": r.change(a, b) for a, b in CHRONOS_WEATHER_PAIRS if a in available and b in available}

    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        show(f"{SPECIAL_REGION}: MAE by forecast day (%, negative: the first model is better)",
             special_by_day(change), decimals=1)
        show_special_quantiles(r)

    show("All regions: MAE over the 7-day window (pp)", r.summary([]))
    window = over_window(change)
    show("All regions: MAE over the 7-day window (%, negative: the first model is better)", with_mean_and_median(window), decimals=1)
    print("The first model is better in: " + ", ".join(f"{name}: {n}/{len(r.regions)} regions" for name, n in (window < 0).sum().items()))
    show("All regions: MAE by forecast day, mean over regions (%, negative: the first model is better)",
         mean_by_day(change), decimals=1)

    show_quantile_summary(r)
    for metric in (f"{INTERVAL}% coverage (%)", f"{INTERVAL}% width"):
        show(f"All regions: {metric.replace('width', 'width (pp)')} by forecast day, mean over regions",
             r.quantile_scores.xs(metric, level="metric").groupby(level="model", sort=False).mean(), decimals=1)

def report_tft(r: Results):
    """TFT from the history of %CFE only."""
    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        show_special_quantiles(r)
    show("All regions: MAE over the 7-day window (pp)", r.summary(r.learned))
    for name in r.new_models:
        show(f"All regions: {name} against each other model, MAE by forecast day, mean over regions (%, negative: {name} is better)",
             mean_by_day({other: r.change(name, other) for other in ["best naive"] + r.saved_models}), decimals=1)
    show_quantile_summary(r)

# By run: the model group, with _weather unless it is run with --no-weather
REPORTS = {"xgboost": report_lags, "xgboost_weather": report_weather,
           "lightgbm": report_lags, "lightgbm_weather": report_weather,
           "chronos": report_chronos, "chronos_weather": report_chronos_weather,
           "tft": report_tft, "tft_weather": report_weather}


# --- CSV files ----------------------------------------------------------------------------------
def save_tables(r: Results, by_hour: dict[str, pd.DataFrame], out_dir: Path):
    """The scores of a run. by_hour: utils.error_by_hour_of_day of each region, empty if it is not to be saved."""
    save_table(r.scores.round(4), out_dir / "scores_by_day.csv")
    if r.quantile_scores is not None:
        save_table(r.quantile_scores.round(4), out_dir / "quantile_scores_by_day.csv")
    if by_hour:
        save_table(pd.concat(by_hour, names=["region"]).round(4), out_dir / "mae_by_hour_of_day.csv")
    if r.details is not None:
        save_table(r.details.round(2), out_dir / f"{SPECIAL_REGION}_weather_importance.csv")
