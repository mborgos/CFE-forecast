from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import utils
from utils import (CHRONOS, CHRONOS_7D, CHRONOS_SMALL, CHRONOS_WX, INTERVAL, LGB_Q, NAIVE, SPECIAL_REGION,
                   XGB, XGB_WX, show)

@dataclass
class Results:
    """Everything the tables are made from."""
    own: list[str]                      # the models of the baseline that was run
    compared: list[str]                 # the models of other baselines, from their saved forecasts
    scores: pd.DataFrame                # point scores by (region, model, metric)
    quantile_scores: pd.DataFrame | None    # the same for the quantile forecasts
    mean_cfe: dict[str, float]          # mean actual %CFE of each region
    details: pd.DataFrame | None        # Prediction.details of SPECIAL_REGION

    def __post_init__(self):
        self.models = list(NAIVE) + self.compared + self.own
        self.regions = list(self.mean_cfe)
        self.mae = self.scores.xs("MAE", level="metric")            # (region, model) x forecast day
        self.best_naive = utils.best_naive(self.mae)

    def mae_of(self, model: str) -> pd.DataFrame:
        """MAE by region and forecast day of a model, or of "best naive", the better naive model of each day."""
        return self.best_naive if model == "best naive" else self.mae.xs(model, level="model")

    def change(self, model: str, other: str) -> pd.DataFrame:
        """MAE of model against other in %, by region and forecast day; negative: model is better."""
        return (self.mae_of(model) / self.mae_of(other) - 1) * 100

    def summary(self, learned: list[str]) -> pd.DataFrame:
        return utils.summary_table(self.mae, self.models, learned, self.mean_cfe)


# --- Parts that several reports share -----------------------------------------------------------
def show_special_scores(r: Results):
    by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], r.models], names=["metric", "model"])
    show(f"{SPECIAL_REGION}: scores by forecast day (pp)", r.scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric))

def with_mean_and_median(table: pd.DataFrame) -> pd.DataFrame:
    """table with the mean and the median over its rows, the regions, added."""
    return pd.concat([table, pd.DataFrame({"mean over regions": table.mean(), "median over regions": table.median()}).T])


# --- One report per baseline --------------------------------------------------------------------
def report_baseline(r: Results):
    quantiles = None if r.quantile_scores is None else r.quantile_scores.xs(LGB_Q, level="model")
    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        against = {"best naive, MAE (pp)": r.best_naive.loc[SPECIAL_REGION]}
        for name in r.own:
            against[f"{name}, MAE (pp)"] = r.mae_of(name).loc[SPECIAL_REGION]
            against[f"{name} against best naive (%)"] = r.change(name, "best naive").loc[SPECIAL_REGION]
        show(f"{SPECIAL_REGION}: learned models against the best naive baseline", pd.DataFrame(against).T)
        if quantiles is not None:
            show(f"{SPECIAL_REGION}: {LGB_Q}, pinball loss (pp) and interval", quantiles.loc[SPECIAL_REGION])

    show("All regions: MAE over the 7-day window (pp)", r.summary(r.own))
    for name in r.own:
        show(f"All regions: {name} against best naive by forecast day (%)", r.change(name, "best naive"), decimals=1)
    show("All regions: MAE by forecast day (pp)", r.mae)
    if quantiles is not None:
        show(f"All regions: {LGB_Q} over the 7-day window", quantiles["all"].unstack("metric"))

def report_weather(r: Results):
    change = r.change(XGB_WX, XGB)
    if SPECIAL_REGION in r.regions:
        if r.details is not None:
            show(f"{SPECIAL_REGION}: {XGB_WX}, share of the total gain (%)", r.details, decimals=1)
        show_special_scores(r)
        show(f"{SPECIAL_REGION}: weather against lags only",
             pd.DataFrame({f"{m}, MAE (pp)": r.mae_of(m).loc[SPECIAL_REGION] for m in ("best naive", XGB, XGB_WX)}
                          | {"weather against lags (%)": change.loc[SPECIAL_REGION]}).T)

    summary = r.summary(r.own)
    summary["weather against lags (%)"] = change["all"]
    show("All regions: MAE over the 7-day window (pp)", summary)
    by_day = change.copy()
    by_day.loc["mean over regions"] = change.mean()
    show(f"All regions: {XGB_WX} against {XGB} by forecast day (%)", by_day, decimals=1)
    show("All regions: MAE by forecast day (pp)", r.mae)

def report_chronos(r: Results):
    assert r.quantile_scores is not None
    chronos = [CHRONOS, CHRONOS_SMALL, CHRONOS_7D]
    summary = r.summary([])

    # Each Chronos model is compared, per region and forecast day, with the best naive model of each day, each
    # learned model, and the region's best baseline over the whole window. That last one is picked on the test
    # scores, which favours the baselines.
    best_name = summary[list(NAIVE) + r.compared].idxmin(axis=1)
    comparators = {m: r.mae_of(m) for m in ["best naive"] + r.compared}
    comparators["best baseline"] = pd.DataFrame({region: r.mae.loc[(region, best_name[region])] for region in r.regions}).T
    change = {(c, name): (r.mae_of(c) / other - 1) * 100              # %, negative: Chronos is better
              for c in chronos for name, other in comparators.items()}

    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        table = pd.DataFrame({key: c.loc[SPECIAL_REGION] for key, c in change.items() if key[1] != "best baseline"}).T
        show(f"{SPECIAL_REGION}: each Chronos model against each baseline, MAE by forecast day (%, negative: Chronos is better)",
             table.rename_axis(["model", "against"]), decimals=1)
        show(f"{SPECIAL_REGION}: quantile forecasts, pinball loss (pp) and interval", r.quantile_scores.loc[SPECIAL_REGION])

    summary["best baseline"] = best_name
    show("All regions: MAE over the 7-day window (pp)", summary)

    window = pd.DataFrame({(name, c): change[(c, name)]["all"] for name in ("best naive", "best baseline") for c in chronos})
    show("All regions: Chronos against the best naive and the best baseline of each region, MAE over the 7-day window "
         "(%, negative: Chronos is better)", with_mean_and_median(window), decimals=1)

    overall = pd.DataFrame({key: c["all"] for key, c in change.items()})
    mean, wins = overall.mean().unstack(), (overall < 0).sum().unstack()
    show(f"All regions: each Chronos model against each baseline, MAE over the 7-day window, mean over regions (%) "
         f"[regions where Chronos is better, of {len(r.regions)}]",
         pd.DataFrame({n: [f"{mean.loc[c, n]:+.1f} [{wins.loc[c, n]}]" for c in chronos] for n in comparators}, index=chronos))
    by_day = pd.DataFrame({c: change[(c, "best baseline")].mean() for c in chronos}).T
    show("All regions: each Chronos model against the best baseline of each region, MAE by forecast day, mean over regions (%)",
         by_day, decimals=1)
    show(f"All regions: quantile forecasts over the 7-day window (target coverage {INTERVAL}%)", utils.quantile_summary(r.quantile_scores))

# Pairs compared on MAE by report_chronos_weather. "best naive": the better naive model of each day.
CHRONOS_WEATHER_PAIRS = [(CHRONOS_WX, CHRONOS), (XGB_WX, XGB), (CHRONOS_WX, XGB_WX), (CHRONOS, XGB), (CHRONOS_WX, "best naive")]

def report_chronos_weather(r: Results):
    assert r.quantile_scores is not None
    available = r.models + ["best naive"]
    change = {f"{a} against {b}": r.change(a, b) for a, b in CHRONOS_WEATHER_PAIRS if a in available and b in available}

    if SPECIAL_REGION in r.regions:
        show_special_scores(r)
        show(f"{SPECIAL_REGION}: MAE by forecast day (%, negative: the first model is better)",
             pd.DataFrame({name: c.loc[SPECIAL_REGION] for name, c in change.items()}).T, decimals=1)
        show(f"{SPECIAL_REGION}: quantile forecasts, pinball loss (pp) and interval", r.quantile_scores.loc[SPECIAL_REGION])

    show("All regions: MAE over the 7-day window (pp)", r.summary([]))
    window = pd.DataFrame({name: c["all"] for name, c in change.items()})
    show("All regions: MAE over the 7-day window (%, negative: the first model is better)", with_mean_and_median(window), decimals=1)
    print("The first model is better in: " + ", ".join(f"{name}: {n}/{len(r.regions)} regions" for name, n in (window < 0).sum().items()))
    show("All regions: MAE by forecast day, mean over regions (%, negative: the first model is better)",
         pd.DataFrame({name: c.mean() for name, c in change.items()}).T, decimals=1)

    show(f"All regions: Chronos-2 quantile forecasts over the 7-day window (target coverage {INTERVAL}%)",
         utils.quantile_summary(r.quantile_scores))
    for metric in (f"{INTERVAL}% coverage (%)", f"{INTERVAL}% width"):
        show(f"All regions: {metric.replace('width', 'width (pp)')} by forecast day, mean over regions",
             r.quantile_scores.xs(metric, level="metric").groupby(level="model", sort=False).mean(), decimals=1)

REPORTS = {"baseline": report_baseline, "weather": report_weather, "chronos": report_chronos,
           "chronos_weather": report_chronos_weather}


# --- CSV files ----------------------------------------------------------------------------------
def save_tables(baseline: str, r: Results, by_hour: dict[str, pd.DataFrame], out_dir: Path):
    """The scores of a run. by_hour: utils.error_by_hour_of_day of each region, empty if it is not to be saved."""
    utils.save_table(r.scores.round(4), out_dir / "scores_by_day.csv")
    if r.quantile_scores is not None:
        # the baseline has one model with quantiles, so its file has no model column
        table = r.quantile_scores.xs(LGB_Q, level="model") if baseline == "baseline" else r.quantile_scores
        utils.save_table(table.round(4), out_dir / "quantile_scores_by_day.csv")
    if by_hour:
        utils.save_table(pd.concat(by_hour, names=["region"]).round(4), out_dir / "mae_by_hour_of_day.csv")
    if baseline == "weather" and r.details is not None:
        utils.save_table(r.details.round(2), out_dir / f"{SPECIAL_REGION}_weather_importance.csv")
