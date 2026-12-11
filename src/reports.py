"""The tables printed in the terminal and the CSV files."""
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import utils
from utils import INTERVAL, NAIVE, SPECIAL_REGION, WEATHER, percent_change, save_table, show

@dataclass
class Results:
    """Everything the tables are made from."""
    new_models: list[str]                   # the models that were run now
    saved_models: list[str]                 # the models they are compared with, from the saved forecasts of other groups
    scores: pd.DataFrame                    # point scores by (region, model, metric)
    quantile_scores: pd.DataFrame | None    # the same for the quantile forecasts
    mean_cfe: dict[str, float]              # mean actual %CFE of each region
    details: pd.DataFrame | None            # Prediction.details of SPECIAL_REGION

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


# --- The report -------------------------------------------------------------------------------
def report(r: Results):
    """The tables of every run: the scores, each model against the best naive model, and each model with the weather
    against the same model without it."""
    against_naive = {f"{m} against best naive": r.change(m, "best naive") for m in r.learned}
    weather = {f"{m} against {m.removesuffix(WEATHER)}": r.change(m, m.removesuffix(WEATHER))
               for m in r.learned if m.endswith(WEATHER) and m.removesuffix(WEATHER) in r.models}
    if SPECIAL_REGION in r.regions:
        if r.details is not None:
            show(f"{SPECIAL_REGION}: features of the model with the weather, share of the total gain (%)", r.details, decimals=1)
        show_special_scores(r)
        show(f"{SPECIAL_REGION}: MAE by forecast day (%, negative: the first model is better)",
             special_by_day(against_naive | weather), decimals=1)
        show_special_quantiles(r)

    show("All regions: MAE over the 7-day window (pp)", r.summary(r.learned))
    show("All regions: MAE by forecast day (pp)", r.mae)
    show("All regions: MAE by forecast day, mean over regions (%, negative: the first model is better)",
         mean_by_day(against_naive | weather), decimals=1)
    if weather:
        window = over_window(weather)
        show("All regions: with the weather against without, MAE over the 7-day window (%, negative: the weather helps)",
             with_mean_and_median(window), decimals=1)
        print("The weather helps in: " + ", ".join(f"{name}: {n}/{len(r.regions)} regions" for name, n in (window < 0).sum().items()))
    show_quantile_summary(r)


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
