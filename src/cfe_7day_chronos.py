"""7-day %CFE forecasts with Chronos-2, a pretrained time-series model, used zero-shot.

Chronos-2 (https://github.com/amazon-science/chronos-forecasting), in its base (120M parameters) and
small (28M) sizes, is given the %CFE series alone, the same series that cfe_7day_baseline.py reads,
and forecasts the same 168 hours from the same test windows. It is not trained on this data. It is
scored against the two naive baselines, computed here, and the learned baselines' test forecasts,
which `cfe_7day_baseline.py --save-forecasts` saves.

This script does not import LightGBM or XGBoost, nor cfe_7day_baseline.py, which does: on macOS their
OpenMP runtime clashes with torch's, and Chronos-2 or a LightGBM fit crashes (segmentation fault). So the
learned baselines are read from their saved forecasts, not fitted here.
"""
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

import plots
import utils
from utils import HISTORY_HOURS, HORIZON_HOURS, INTERVAL, NAIVE, QUANTILES, SPECIAL_REGION, show

OUT_DIR = utils.RESULTS_DIR / "cfe_7day_chronos"
BASELINE = "cfe_7day_baseline"      # the script whose saved test forecasts are compared (run it with --save-forecasts first)

CHRONOS, SMALL, CHRONOS_7D = "Chronos-2", "Chronos-2 small", "Chronos-2 (7 days)"
SIZES = {CHRONOS: "amazon/chronos-2", SMALL: "autogluon/chronos-2-small"}      # Hugging Face model of each size
CONTEXT_HOURS = None                # hours of %CFE before each forecast start; None = the models' maximum (8192 h, ~341 days)
BATCH_SIZE = 64                     # series per forward pass (a forecast with covariates counts each of them)
CHRONOS_MODELS = [CHRONOS, SMALL, CHRONOS_7D]


# --- Chronos-2 ----------------------------------------------------------------------------------
# - What it is: a transformer pretrained on a large collection of real and synthetic time series.
#   From the context (the series before the forecast start) it returns quantiles for every hour
#   ahead in one pass, up to 1024 hours, so the 168 hours need no rollout. It is used zero-shot:
#   no training or tuning on this data. Its forecasts are deterministic (no sampling).
# - Inputs: the %CFE series only, with no calendar and no weather.
#     Chronos-2, Chronos-2 small   the last CONTEXT_HOURS hours before the forecast start (all of
#                                  them when the data is shorter)
#     Chronos-2 (7 days)           the base model given only the 168 hours of history that every
#                                  other model sees: how much of its score comes from more history
# - Outputs: the QUANTILES (0.1, 0.5, 0.9), clipped to 0-100. The median is its point forecast and
#   the 0.1-0.9 range its 80% interval, as for LightGBM quantile.
# - Training data: Chronos-2 was released on 20 Oct 2025, so test periods after that date cannot
#   have been in its training data.

def load_chronos(model: str) -> Chronos2Pipeline:
    """The pipeline on the GPU if there is one (CUDA, or Apple's MPS), on the CPU otherwise.
    The weights are downloaded from Hugging Face on the first run and cached."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return Chronos2Pipeline.from_pretrained(model, device_map=device)

def contexts(cfe: pd.Series, starts: pd.DatetimeIndex, hours: int) -> list[np.ndarray]:
    """For each forecast, the last `hours` hours of %CFE before its start, fewer near the start of the data."""
    y, rows = cfe.to_numpy(np.float32), cfe.index.get_indexer(starts)
    return [y[max(0, r - hours):r] for r in rows]

def chronos_forecast(pipeline: Chronos2Pipeline, context: list[np.ndarray] | list[dict], batch_size: int = BATCH_SIZE) -> np.ndarray:
    """(forecast, hour ahead, quantile) array for QUANTILES. context: one %CFE context per forecast, or one dict per
    forecast with covariates as well (see cfe_7day_chronos_weather.py). Sorting each row keeps the quantiles from crossing."""
    q, _ = pipeline.predict_quantiles(context, prediction_length=HORIZON_HOURS, quantile_levels=QUANTILES, batch_size=batch_size)
    q = torch.stack(q)[:, 0].float().cpu().numpy()             # one variate per series: (forecast, hour ahead, quantile)
    return np.sort(np.clip(q, 0, 100), axis=-1)


# --- Run ----------------------------------------------------------------------------------------

class Run(NamedTuple):
    starts: pd.DatetimeIndex
    history: np.ndarray
    actual: np.ndarray
    forecasts: dict[str, np.ndarray]    # model -> (forecast, hour ahead)
    quantiles: dict[str, np.ndarray]    # model -> (forecast, hour ahead, quantile)

def scores(runs: dict[str, Run], models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """utils.score of each model, by (region, model, metric), and utils.score_quantiles of every model with quantiles."""
    point = {r: pd.concat({m: utils.score(run.actual, run.forecasts[m]) for m in models}, names=["model", "metric"])
             for r, run in runs.items()}
    quantile = {r: pd.concat({m: utils.score_quantiles(run.actual, q) for m, q in run.quantiles.items()}, names=["model", "metric"])
                for r, run in runs.items()}
    return pd.concat(point, names=["region"]), pd.concat(quantile, names=["region"])

def report(runs: dict[str, Run], learned: list[str]):
    baselines = list(NAIVE) + learned
    models = baselines + CHRONOS_MODELS
    all_scores, all_q = scores(runs, models)
    all_mae = all_scores.xs("MAE", level="metric")                     # (region, model) x forecast day
    regions = list(runs)
    summary = utils.summary_table(all_mae, models, [], {r: run.actual.mean() for r, run in runs.items()})

    # What each Chronos model is compared with, region x forecast day (pp): the best naive model of each
    # day (as in the baseline), each learned model, and the best baseline of each region over the whole
    # window. The last is picked on the test scores, which favours the baselines.
    best_name = summary[baselines].idxmin(axis=1)
    comparators = {"best naive": utils.best_naive(all_mae)} | {m: all_mae.xs(m, level="model") for m in learned}
    comparators["best baseline"] = pd.DataFrame({r: all_mae.loc[(r, best_name[r])] for r in regions}).T
    change = {(c, name): (all_mae.xs(c, level="model") / other - 1) * 100              # %, negative: Chronos is better
              for c in CHRONOS_MODELS for name, other in comparators.items()}

    if SPECIAL_REGION in runs:
        by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], models], names=["metric", "model"])
        show(f"{SPECIAL_REGION}: scores by forecast day (pp)", all_scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric))
        table = pd.DataFrame({key: c.loc[SPECIAL_REGION] for key, c in change.items() if key[1] != "best baseline"}).T
        show(f"{SPECIAL_REGION}: each Chronos model against each baseline, MAE by forecast day (%, negative: Chronos is better)",
             table.rename_axis(["model", "against"]), decimals=1)
        show(f"{SPECIAL_REGION}: quantile forecasts, pinball loss (pp) and interval", all_q.loc[SPECIAL_REGION])

    summary["best baseline"] = best_name
    show("All regions: MAE over the 7-day window (pp)", summary)

    window = pd.DataFrame({(name, c): change[(c, name)]["all"] for name in ("best naive", "best baseline") for c in CHRONOS_MODELS})
    window.loc["mean over regions"] = window.mean()
    window.loc["median over regions"] = window.iloc[:-1].median()
    show("All regions: Chronos against the best naive and the best baseline of each region, MAE over the 7-day window "
         "(%, negative: Chronos is better)", window, decimals=1)

    overall = pd.DataFrame({key: c["all"] for key, c in change.items()})
    mean, wins = overall.mean().unstack(), (overall < 0).sum().unstack()
    show(f"All regions: each Chronos model against each baseline, MAE over the 7-day window, mean over regions (%) "
         f"[regions where Chronos is better, of {len(regions)}]",
         pd.DataFrame({n: [f"{mean.loc[c, n]:+.1f} [{wins.loc[c, n]}]" for c in CHRONOS_MODELS] for n in comparators}, index=CHRONOS_MODELS))
    by_day = pd.DataFrame({c: change[(c, "best baseline")].mean() for c in CHRONOS_MODELS}).T
    show("All regions: each Chronos model against the best baseline of each region, MAE by forecast day, mean over regions (%)",
         by_day, decimals=1)
    show(f"All regions: quantile forecasts over the 7-day window (target coverage {INTERVAL}%)", utils.quantile_summary(all_q))

    print()
    plots.save_figure(plots.plot_regions(summary, list(NAIVE)[1:] + learned + [CHRONOS, SMALL]), OUT_DIR / "all_regions_mae.png")
    utils.save_table(all_scores.round(4), OUT_DIR / "scores_by_day.csv")
    utils.save_table(all_q.round(4), OUT_DIR / "quantile_scores_by_day.csv")

def main(argv=None):
    settings = utils.parse_settings(utils.settings_parser(
        "Chronos-2, zero-shot on the %CFE series, against the naive, XGBoost and LightGBM baselines."), argv)
    regions = utils.find_regions(settings.regions)
    plots.setup()
    if settings.save_forecasts:
        (OUT_DIR / "forecasts").mkdir(parents=True, exist_ok=True)
    pipelines = {name: load_chronos(model) for name, model in SIZES.items()}
    context_hours = {name: CONTEXT_HOURS or p.model_context_length for name, p in pipelines.items()}
    print(", ".join(f"{name} ({SIZES[name]}) on {p.model.device}, context {context_hours[name]} h" for name, p in pipelines.items())
          + f"; {CHRONOS_7D}: {SIZES[CHRONOS]}, context {HISTORY_HOURS} h")

    runs = {}
    for region in regions:
        t0 = time.time()
        cfe = utils.load_region(region, settings.start, settings.end)
        _, test_start, test_end = utils.split_dates(cfe)
        starts, history, actual = utils.make_windows(cfe)
        forecasts = {name: f(history) for name, f in NAIVE.items()}
        quantiles, shortest = {}, {}
        for name, pipeline in pipelines.items():
            context = contexts(cfe, starts, context_hours[name])
            quantiles[name] = chronos_forecast(pipeline, context)
            shortest[name] = min(len(c) for c in context)
        quantiles[CHRONOS_7D] = chronos_forecast(pipelines[CHRONOS], list(history.astype(np.float32)))
        for name in CHRONOS_MODELS:
            forecasts[name] = quantiles[name][..., QUANTILES.index(0.5)]
        saved, saved_quantiles = utils.load_saved_forecasts(BASELINE, region, starts, actual)
        learned = [m for m in saved if m not in NAIVE]          # the naive baselines are computed again above
        forecasts |= {m: saved[m] for m in learned}
        quantiles |= saved_quantiles
        runs[region] = Run(starts, history, actual, forecasts, quantiles)
        short = [f"{name} context only {n} h for the first forecast" for name, n in shortest.items() if n < context_hours[name]]
        print(f"{region}: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, {len(starts)} forecasts, "
              + "".join(f"{s}, " for s in short)
              + (f"baseline forecasts: {', '.join(learned)}, " if learned else "no saved baseline forecasts, ")
              + f"{time.time() - t0:.0f}s")

    # The learned baselines are compared only where every region has their forecasts
    learned = [m for m in runs[regions[0]].forecasts if m not in NAIVE and m not in CHRONOS_MODELS
               and all(m in run.forecasts for run in runs.values())]
    without = [r for r, run in runs.items() if not set(run.forecasts) - set(NAIVE) - set(CHRONOS_MODELS)]
    if without:
        print(f"\nNo saved forecasts of the learned baselines for {', '.join(without)}, so Chronos is compared "
              f"with the naive baselines only. Run `python src/{BASELINE}.py --save-forecasts` first, with the same "
              f"--regions, --start and --end, to compare it with XGBoost and LightGBM too.")
    for run in runs.values():
        for m in set(run.quantiles) - set(CHRONOS_MODELS) - set(learned):
            del run.quantiles[m]

    for region, run in runs.items():
        if settings.save_forecasts:
            utils.forecast_table(run.starts, run.actual, {m: run.forecasts[m] for m in list(NAIVE) + learned + CHRONOS_MODELS},
                                 run.quantiles).to_csv(OUT_DIR / "forecasts" / f"{region}_forecasts.csv", index=False, float_format="%.3f")
        if region == SPECIAL_REGION:
            shown = {m: run.forecasts[m] for m in list(NAIVE)[1:] + learned + [CHRONOS, SMALL]}
            plots.save_figure(plots.plot_example(region, run.starts, run.history, run.actual, shown, band=run.quantiles[CHRONOS],
                                                 band_name=CHRONOS), OUT_DIR / f"{region}_example_forecast.png")
            every = {m: run.forecasts[m] for m in list(NAIVE) + learned + CHRONOS_MODELS}
            plots.save_figure(plots.plot_error_by_hour(region, run.actual, every, run.starts), OUT_DIR / f"{region}_error_by_hour.png")

    report(runs, learned)

if __name__ == "__main__":
    main()
