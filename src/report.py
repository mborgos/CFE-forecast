from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import plots
import utils
from utils import NAIVE, SPECIAL_REGION, show

@dataclass
class Table:
    """A table a model adds to the report: shown in the terminal and saved to the results folder."""
    title: str
    csv: str                        # file name in the results folder
    data: pd.DataFrame
    decimals: int = 2
    view: Callable[[pd.DataFrame], pd.DataFrame] | None = None    # what the terminal shows (default: data)

@dataclass
class RegionResult:
    """The test forecasts of one region: utils.make_windows, then one (forecast, hour ahead) array per model."""
    starts: pd.DatetimeIndex
    history: np.ndarray
    actual: np.ndarray
    forecasts: dict[str, np.ndarray]
    quantiles: np.ndarray | None = None                 # (forecast, hour ahead, quantile) of the report's quantile model
    tables: list[Table] = field(default_factory=list)   # per-region tables: the regions' are put together in one CSV
    forecast_tables: dict[str, pd.DataFrame] = field(default_factory=dict)  # more CSVs for forecasts/, with --save-forecasts

def write_report(results: dict[str, RegionResult], out_dir: Path, learned: list[str], *,
                 quantile_model: str | None = None, comparisons: Sequence[tuple[str, str]] = (),
                 other_results: Sequence[str] = (), plot_models: list[str] | None = None, by_region: bool = False,
                 save_forecasts: bool = False, tables: Sequence[Table] = (), figures: dict | None = None):
    """learned: the models compared with the best naive baseline (the report shows the naive baselines too).
    quantile_model: the model whose quantile forecasts are in RegionResult.quantiles.
    comparisons: (model, other model) pairs whose MAE is compared, e.g. with and without weather.
    other_results: results folders of other models, whose last MAE is shown next to these models'.
    plot_models: the models of the all-regions charts (default: every model).
    by_region: error charts of every region in by_region/, and the error by hour of day of all regions.
    tables, figures: more output, for the whole run ({file name: figure} for figures)."""
    models = list(NAIVE) + learned
    plot_models = plot_models or models
    plots.setup()
    if save_forecasts:
        (out_dir / "forecasts").mkdir(parents=True, exist_ok=True)

    # every region
    for region, r in results.items():
        if save_forecasts:
            utils.forecast_table(r.starts, r.actual, r.forecasts, r.quantiles, quantile_model or "").to_csv(
                out_dir / "forecasts" / f"{region}_forecasts.csv", index=False, float_format="%.3f")
            for name, table in r.forecast_tables.items():
                table.to_csv(out_dir / "forecasts" / name, index=False, float_format="%.3f")
        if by_region:
            plots.save_figure(plots.plot_error_by_hour(region, r.actual, r.forecasts, r.starts), out_dir / "by_region" / f"{region}_error_by_hour.png")
            plots.save_figure(plots.plot_error_by_hour_of_day(region, utils.error_by_hour_of_day(region, r.starts, r.actual, r.forecasts), len(r.starts)),
                              out_dir / "by_region" / f"{region}_error_by_hour_of_day.png")
        if region == SPECIAL_REGION:
            plots.save_figure(plots.plot_example(region, r.starts, r.history, r.actual, r.forecasts, band=r.quantiles, band_name=quantile_model or ""),
                              out_dir / f"{region}_example_forecast.png")
            if not by_region:
                plots.save_figure(plots.plot_error_by_hour(region, r.actual, r.forecasts, r.starts), out_dir / f"{region}_error_by_hour.png")

    scores = {region: pd.concat({name: utils.score(r.actual, f) for name, f in r.forecasts.items()}, names=["model", "metric"])
              for region, r in results.items()}
    all_scores = pd.concat(scores, names=["region"])
    all_mae = all_scores.xs("MAE", level="metric")
    best_naive = utils.best_naive(all_mae)
    q_scores = {region: utils.score_quantiles(r.actual, r.quantiles) for region, r in results.items() if r.quantiles is not None}
    all_q = pd.concat(q_scores, names=["region", "metric"]) if q_scores else None
    change = {f"{a} against {b} (%)": (all_mae.xs(a, level="model") / all_mae.xs(b, level="model") - 1) * 100 for a, b in comparisons}

    # special region
    if SPECIAL_REGION in scores:
        by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], models], names=["metric", "model"])
        show(f"{SPECIAL_REGION}: scores by forecast day (pp)", all_scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric))
        against = {"best naive, MAE (pp)": best_naive.loc[SPECIAL_REGION]}
        for name in learned:
            mae = all_mae.loc[(SPECIAL_REGION, name)]
            against[f"{name}, MAE (pp)"] = mae
            against[f"{name} against best naive (%)"] = (mae / best_naive.loc[SPECIAL_REGION] - 1) * 100
        for title, table in change.items():
            against[title] = table.loc[SPECIAL_REGION]
        show(f"{SPECIAL_REGION}: learned models against the best naive baseline", pd.DataFrame(against).T)
        if all_q is not None and SPECIAL_REGION in q_scores:
            show(f"{SPECIAL_REGION}: {quantile_model}, pinball loss (pp) and interval", all_q.loc[SPECIAL_REGION])

    # all regions
    mean_cfe = {region: float(r.actual.mean()) for region, r in results.items()}
    summary = utils.summary_table(all_mae, models, learned, mean_cfe)
    for title, table in change.items():
        summary[title] = table["all"]
    others, sources = utils.other_results(other_results, exclude=models)
    for name in others.columns:
        summary[name] = others[name].reindex(summary.index)
    show("All regions: MAE over the 7-day window (pp)", summary)
    for line in sources:
        print(f"({line}, that model's last run; comparable only if it used the same data period)")
    for name in learned:
        show(f"All regions: {name} against best naive by forecast day (%)", (all_mae.xs(name, level="model") / best_naive - 1) * 100, decimals=1)
    for title, table in change.items():
        by_day = table.copy()
        by_day.loc["mean over regions"] = table.mean()
        show(f"All regions: {title.removesuffix(' (%)')} by forecast day (%)", by_day, decimals=1)
    show("All regions: MAE by forecast day (pp)", all_mae)
    if all_q is not None:
        show(f"All regions: {quantile_model} over the 7-day window", all_q["all"].unstack("metric"))
    region_tables: dict[str, list[tuple[str, Table]]] = {}
    for region, r in results.items():
        for t in r.tables:
            region_tables.setdefault(t.csv, []).append((region, t))
    combined = [Table(ts[0][1].title, csv, pd.concat({region: t.data for region, t in ts}, names=["region"]), ts[0][1].decimals, ts[0][1].view)
                for csv, ts in region_tables.items()]
    for t in [*combined, *tables]:
        show(t.title, t.view(t.data) if t.view else t.data, decimals=t.decimals)

    print()
    plots.save_figure(plots.plot_regions(summary, plot_models + [m for m in others.columns if m in plots.COLORS]), out_dir / "all_regions_mae.png")
    if by_region:
        by_hour = {region: utils.error_by_hour_of_day(region, r.starts, r.actual, r.forecasts) for region, r in results.items()}
        plots.save_figure(plots.plot_regions_by_hour_of_day(by_hour, plot_models), out_dir / "all_regions_error_by_hour_of_day.png")
        utils.save_table(pd.concat(by_hour, names=["region"]).round(4), out_dir / "mae_by_hour_of_day.csv")
    for name, fig in (figures or {}).items():
        plots.save_figure(fig, out_dir / name)
    utils.save_table(all_scores.round(4), out_dir / "scores_by_day.csv")
    if all_q is not None:
        utils.save_table(all_q.round(4), out_dir / "quantile_scores_by_day.csv")
    for t in [*combined, *tables]:
        utils.save_table(t.data.round(4), out_dir / t.csv)
    return all_scores
