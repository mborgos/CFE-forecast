"""7-day %CFE forecasts with Chronos-2, a pretrained time-series model, used zero-shot, without and with GFS weather.

    python src/main.py chronos                   Chronos-2 without and with the weather as covariates
    python src/main.py chronos --no-weather      Chronos-2 and Chronos-2 small, from the %CFE series alone
    python src/main.py chronos3                  Chronos-3, with the weather as covariates (--no-weather: without)

Chronos-2 (https://github.com/amazon-science/chronos-forecasting), base (120M parameters) and small (28M),
forecasts the same test windows as the other models, with no training on this data. With the weather, it is also
given the five GFS variables that XGBoost + weather uses, over the context and for the 168 hours ahead, and the
intervals are also returned calibrated on the validation period. Chronos-3 (group chronos3, configs/chronos3.json), its
successor, is used the same way, through its DataFrame interface (predict_df).
"""
from functools import cache
import time
from typing import Any, cast
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
import utils
from utils import (CALIBRATED, CHRONOS, CHRONOS3, CHRONOS_7D, HORIZON_DAYS, HORIZON_HOURS, MEDIAN, QUANTILES,
                   WEATHER, WEATHER_COLUMNS, Prediction, RegionInputs, Weather, load_config)

CONFIG = load_config("chronos")
CONFIG3 = load_config("chronos3")
SIZES: dict[str, str] = CONFIG["models"] | {CHRONOS3: CONFIG3["model"]}
CONTEXT_HOURS: int | None = CONFIG["context_hours"]
BATCH_SIZE: int = CONFIG["batch_size"]
VARIABLES = list(WEATHER_COLUMNS)       # wind speed, temperature, dew point, solar radiation, precipitation

# --- Chronos-2 ----------------------------------------------------------------------------------
# - A transformer pretrained on many real and synthetic time series. From the context (the series before
#   the forecast start) it returns quantiles for all 168 hours ahead in one deterministic pass. Zero-shot:
#   no training or tuning on this data.
# - Inputs: %CFE only, no calendar or weather (the weather is added below). Chronos-2 and Chronos-2 small see the last context_hours
#   hours; Chronos-2 (7 days) is the base model given only the 168 hours the other models see, to show
#   how much of its score comes from the longer history.
# - Outputs: the QUANTILES, clipped to 0-100. The median is the point forecast, 0.1-0.9 the 80% interval.
# - Leakage: Chronos-2 was released on 20 Oct 2025, so a test period after that date was not in its training data.
#   Chronos-3's model card gives 15 Jan 2025 as the end of its real training data (CONFIG3["training_cutoff"]); a run
#   whose validation or test forecasts start before it gets a warning.

@cache
def load_chronos(name: str) -> tuple[Any, int]:
    """The pipeline of a model in SIZES, on CUDA, Apple's MPS or the CPU, whichever is available, and the hours of
    context to give it. Loaded once per run; the weights are downloaded once and cached."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == CHRONOS3:
        try:
            from chronos import Chronos3Pipeline
        except ImportError:
            raise SystemExit("Chronos-3 needs chronos-forecasting 3.0 or newer: pip install -r requirements.txt") from None
        pipeline = Chronos3Pipeline.from_pretrained(SIZES[name], device_map=device)
        context_hours = CONFIG3["context_hours"] or getattr(pipeline, "model_context_length", 8192)
        print(f"    loaded {name} ({SIZES[name]}) on {device}, context {context_hours} h", flush=True)
        return pipeline, context_hours
    pipeline = Chronos2Pipeline.from_pretrained(SIZES[name], device_map=device)
    context_hours = CONTEXT_HOURS or pipeline.model_context_length
    print(f"    loaded {name} ({SIZES[name]}) on {pipeline.model.device}, context {context_hours} h", flush=True)
    return pipeline, context_hours

def contexts(cfe: pd.Series, starts: pd.DatetimeIndex, hours: int) -> list[np.ndarray]:
    """The last `hours` hours of %CFE before each start (fewer near the start of the data)."""
    y, rows = cfe.to_numpy(np.float32), cfe.index.get_indexer(starts)
    return [y[max(0, r - hours):r] for r in rows]

def chronos_forecast(pipeline: Any, context: list[np.ndarray] | list[dict], starts: pd.DatetimeIndex) -> np.ndarray:
    """Quantile forecasts as (forecast, hour ahead, quantile). context: one %CFE array per forecast, or one dict
    per forecast with covariates (see weather_inputs), ending the hour before each of starts. Clipped to 0-100 and
    sorted so quantiles never cross."""
    if not isinstance(pipeline, Chronos2Pipeline):
        return chronos3_forecast(pipeline, context, starts)
    q, _ = pipeline.predict_quantiles(context, prediction_length=HORIZON_HOURS, quantile_levels=QUANTILES, batch_size=BATCH_SIZE)
    q = torch.stack(q)[:, 0].float().cpu().numpy()             # the single target variate: (forecast, hour ahead, quantile)
    return np.sort(np.clip(q, 0, 100), axis=-1)

def chronos3_forecast(pipeline: Any, context: list[np.ndarray] | list[dict], starts: pd.DatetimeIndex) -> np.ndarray:
    """chronos_forecast with Chronos-3, through predict_df: each forecast is one series (id) of the context, with the
    past covariates as extra columns, and its future covariates are given in future_df."""
    items = [item if isinstance(item, dict) else {"target": item} for item in context]
    hour = pd.Timedelta(hours=1)
    context_df = pd.concat([pd.DataFrame({"id": i, "timestamp": start - hour * np.arange(len(item["target"]), 0, -1),
                                          "target": item["target"], **item.get("past_covariates", {})})
                            for i, (item, start) in enumerate(zip(items, starts))], ignore_index=True)
    future_df = None
    if "future_covariates" in items[0]:
        future_df = pd.concat([pd.DataFrame({"id": i, "timestamp": start + hour * np.arange(HORIZON_HOURS),
                                             **item["future_covariates"]})
                               for i, (item, start) in enumerate(zip(items, starts))], ignore_index=True)
    pred = pipeline.predict_df(context_df, future_df=future_df, prediction_length=HORIZON_HOURS, quantile_levels=QUANTILES,
                               id_column="id", timestamp_column="timestamp", target="target")
    columns = {str(c): c for c in pred.columns}                 # one column per quantile level, named after it, e.g. "0.1"
    if any(str(q) not in columns for q in QUANTILES) or len(pred) != len(items) * HORIZON_HOURS:
        raise SystemExit(f"Chronos-3 returned an unexpected table: {len(pred)} rows, columns {list(columns)}; expected "
                         f"{len(items) * HORIZON_HOURS} rows and a column for each quantile in {QUANTILES}")
    pred = pred.sort_values(["id", "timestamp"])
    q = pred[[columns[str(q)] for q in QUANTILES]].to_numpy(np.float32).reshape(len(items), HORIZON_HOURS, len(QUANTILES))
    return np.sort(np.clip(q, 0, 100), axis=-1)

def chronos_forecast_progress(pipeline: Any, context: list[np.ndarray] | list[dict], starts: pd.DatetimeIndex,
                              label: str) -> np.ndarray:
    """chronos_forecast in chunks of one batch each, printing a progress line that updates after each chunk.
    A chunk is as many forecasts as fit in one batch (each covariate counts as a series), so it is no slower."""
    first = context[0]
    series = 1 + len(first.get("past_covariates", {})) if isinstance(first, dict) else 1
    batch = BATCH_SIZE if isinstance(pipeline, Chronos2Pipeline) else CONFIG3["batch_size"]
    chunk = max(1, batch // series)
    out, t0 = [], time.time()
    for i in range(0, len(context), chunk):
        out.append(chronos_forecast(pipeline, context[i:i + chunk], starts[i:i + chunk]))
        print(f"\r    {label}: {min(i + chunk, len(context))}/{len(context)} forecasts, {time.time() - t0:.0f}s",
              end="", flush=True)
    return np.concatenate(out)


# --- Weather as Chronos-2 covariates ------------------------------------------------------------
# The weather of XGBoost + weather in tree_features.py (same variables, repairs and GFS run per forecast), given as:
#   past covariates     over the context hours, from each day's own run at leads 0-23 (near-observed weather)
#   future covariates   over the 168 hours ahead, from the 00 UTC run of the start day
# Missing weather is NaN, which Chronos-2 treats as missing. It is not told how %CFE depends on the weather:
# it infers that from the context, where it sees both.

def weather_inputs(weather: Weather, starts: pd.DatetimeIndex, context: list[np.ndarray]) -> list[dict]:
    """One Chronos-2 input per forecast: the %CFE context as target, the weather over the same hours as past
    covariates, and the forecast for the 168 hours ahead as future covariates."""
    hours = max(len(target) for target in context)
    past = utils.past_weather(weather, starts, hours)              # (forecast, hour, variable)
    future = utils.forecast_weather(weather, starts)               # (forecast, hour ahead, variable)
    return [{"target": target,
             "past_covariates": {v: past[i, hours - len(target):, j] for j, v in enumerate(VARIABLES)},
             "future_covariates": {v: future[i, :, j] for j, v in enumerate(VARIABLES)}}
            for i, target in enumerate(context)]

# --- Calibrated intervals -----------------------------------------------------------------------
# - Why: the past covariates are near-observed weather, the future ones forecasts up to 7 days ahead.
#   Chronos-2 trusts both equally, so with the weather its intervals get too narrow as the lead grows.
# - How: both Chronos models also forecast the validation period (the VAL_MONTHS before the test period).
#   calibrate_quantiles then shifts the 0.1 and 0.9 quantiles of each forecast day until 10% and 90%
#   of the validation actuals fall below them. The median, the point forecast, is unchanged.
# - Caveats: validation and test months are different seasons. Part of the validation period predates
#   Chronos-2's release; if it was in the training data, the calibrated intervals are too narrow.

def calibrate_quantiles(cal_actual: np.ndarray, cal_quantiles: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """quantiles (forecast, hour ahead, quantile) calibrated on the same model's forecasts of an earlier period
    (cal_actual, cal_quantiles). For each forecast day, each quantile alpha except the median is shifted by the
    alpha-quantile of actual - q over that day's calibration hours, so that a share alpha of them falls below
    it. The median, the point forecast, is unchanged, and no quantile crosses it."""
    errors = (cal_actual[..., None] - cal_quantiles).reshape(len(cal_actual), HORIZON_DAYS, 24, len(QUANTILES))
    shift = np.array([[0.0 if alpha == 0.5 else np.quantile(errors[:, k, :, j], alpha) for j, alpha in enumerate(QUANTILES)]
                      for k in range(HORIZON_DAYS)])                         # (forecast day, quantile)
    shifted = np.clip(quantiles + np.repeat(shift, 24, axis=0), 0, 100)
    median = quantiles[..., [MEDIAN]]
    return np.concatenate([np.sort(np.minimum(shifted[..., :MEDIAN], median), axis=-1), median,
                           np.sort(np.maximum(shifted[..., MEDIAN + 1:], median), axis=-1)], axis=-1)


# --- Forecasts of one region --------------------------------------------------------------------
def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    cfe, weather, notes = inputs.cfe, inputs.weather, []

    def forecast(name: str, starts: pd.DatetimeIndex, history: np.ndarray, period: str) -> np.ndarray:
        label = f"{period:10} {name}"
        if name == CHRONOS_7D:
            return chronos_forecast_progress(load_chronos(CHRONOS)[0], list(history.astype(np.float32)), starts, label)
        base = name.removesuffix(WEATHER)
        pipeline, context_hours = load_chronos(base if base in SIZES else CHRONOS)
        context = contexts(cfe, starts, context_hours)
        if period == "test" and (shortest := min(len(c) for c in context)) < context_hours:
            notes.append(f"{name} context only {shortest} h for the first forecast")
        if name.endswith(WEATHER):
            print(f"{label}: preparing weather covariates...", flush=True)
            context = weather_inputs(weather, starts, context)
        return chronos_forecast_progress(pipeline, context, starts, label)

    if any(m.startswith(CHRONOS3) for m in models):
        first = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))[0] if weather is not None else inputs.starts[0]
        if first < pd.Timestamp(CONFIG3["training_cutoff"], tz=first.tz):
            print(f"WARNING: forecasts from {first:%Y-%m-%d}, before the end of Chronos-3's training data "
                  f"({CONFIG3['training_cutoff']}): it may have seen them", flush=True)
            notes.append("WARNING: Chronos-3 may have seen this period")
    quantiles = {name: forecast(name, inputs.starts, inputs.history, "test") for name in models}
    if weather is not None:
        val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
        val_starts, val_history, val_actual = utils.make_windows(cfe, val_start, test_start)
        for name in models:
            val_quantiles = forecast(name, val_starts, val_history, "validation")
            quantiles[name + CALIBRATED] = calibrate_quantiles(val_actual, val_quantiles, quantiles[name])
        notes.append(f"{len(val_starts)} validation forecasts")
        if uncovered := utils.share_without_weather(weather, val_starts):
            notes.append(f"no weather for {uncovered:.1f}% of validation hours")
    forecasts = {name: quantiles[name][..., MEDIAN] for name in models}
    return Prediction(forecasts, quantiles, note=", ".join(notes))
