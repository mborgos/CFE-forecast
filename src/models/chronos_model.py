"""7-day %CFE forecasts with Chronos-2, a pretrained time-series model, used zero-shot, without and with GFS weather.

    python src/main.py chronos                   Chronos-2 without and with the weather as covariates
    python src/main.py chronos --no-weather      Chronos-2 and Chronos-2 small, from the %CFE series alone

Chronos-2 (https://github.com/amazon-science/chronos-forecasting), base (120M parameters) and small (28M),
forecasts the same test windows as the other models, with no training on this data. With the weather, it is also
given the five GFS variables that XGBoost + weather uses, over the context and for the 168 hours ahead, and the
intervals are also returned calibrated on the validation period.
"""
from functools import cache
import time
from typing import cast
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
import utils
from utils import (CALIBRATED, CHRONOS, CHRONOS_7D, CHRONOS_WX, HORIZON_DAYS, HORIZON_HOURS, MEDIAN, QUANTILES,
                   WEATHER_COLUMNS, Prediction, RegionInputs, Weather, load_config)

CONFIG = load_config("chronos")
SIZES: dict[str, str] = CONFIG["models"]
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

@cache
def load_chronos(name: str) -> tuple[Chronos2Pipeline, int]:
    """The pipeline of a model in SIZES, on CUDA, Apple's MPS or the CPU, whichever is available, and the hours of
    context to give it. Loaded once per run; the weights are downloaded once and cached."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    pipeline = Chronos2Pipeline.from_pretrained(SIZES[name], device_map=device)
    context_hours = CONTEXT_HOURS or pipeline.model_context_length
    print(f"    loaded {name} ({SIZES[name]}) on {pipeline.model.device}, context {context_hours} h", flush=True)
    return pipeline, context_hours

def contexts(cfe: pd.Series, starts: pd.DatetimeIndex, hours: int) -> list[np.ndarray]:
    """The last `hours` hours of %CFE before each start (fewer near the start of the data)."""
    y, rows = cfe.to_numpy(np.float32), cfe.index.get_indexer(starts)
    return [y[max(0, r - hours):r] for r in rows]

def chronos_forecast(pipeline: Chronos2Pipeline, context: list[np.ndarray] | list[dict]) -> np.ndarray:
    """Quantile forecasts as (forecast, hour ahead, quantile). context: one %CFE array per forecast, or one dict
    per forecast with covariates (see weather_inputs). Clipped to 0-100 and sorted so quantiles never cross."""
    q, _ = pipeline.predict_quantiles(context, prediction_length=HORIZON_HOURS, quantile_levels=QUANTILES, batch_size=BATCH_SIZE)
    q = torch.stack(q)[:, 0].float().cpu().numpy()             # the single target variate: (forecast, hour ahead, quantile)
    return np.sort(np.clip(q, 0, 100), axis=-1)

def chronos_forecast_progress(pipeline: Chronos2Pipeline, context: list[np.ndarray] | list[dict], label: str) -> np.ndarray:
    """chronos_forecast in chunks of one batch each, printing a progress line that updates after each chunk.
    A chunk is as many forecasts as fit in one batch (each covariate counts as a series), so it is no slower."""
    first = context[0]
    series = 1 + len(first.get("past_covariates", {})) if isinstance(first, dict) else 1
    chunk = max(1, BATCH_SIZE // series)
    out, t0 = [], time.time()
    for i in range(0, len(context), chunk):
        out.append(chronos_forecast(pipeline, context[i:i + chunk]))
        print(f"\r    {label}: {min(i + chunk, len(context))}/{len(context)} forecasts, {time.time() - t0:.0f}s",
              end="", flush=True)
    print()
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

def chronos_quantiles(pipeline, cfe: pd.Series, weather: Weather, starts: pd.DatetimeIndex, context_hours: int,
                      models: list[str], period: str) -> dict[str, np.ndarray]:
    """The forecasts of the chosen models, CHRONOS or CHRONOS_WX: {model: (forecast, hour ahead, quantile)}."""
    # With the weather a forecast is 6 series, so a batch holds ~10 forecasts: as fast on an M4, far less memory
    context = contexts(cfe, starts, context_hours)
    quantiles = {}
    for name in models:
        inputs = context
        if name == CHRONOS_WX:
            print(f"    {period:10} preparing weather covariates...", flush=True)
            inputs = weather_inputs(weather, starts, context)
        quantiles[name] = chronos_forecast_progress(pipeline, inputs, f"{period:10} {name}")
    return quantiles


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
def predict_lags(inputs: RegionInputs, models: list[str]) -> Prediction:
    """The test windows forecast by the chosen models: CHRONOS, CHRONOS_SMALL or CHRONOS_7D, which is CHRONOS given only
    the 7 days of history."""
    quantiles, short = {}, []
    for name in models:
        if name == CHRONOS_7D:
            pipeline, _ = load_chronos(CHRONOS)
            quantiles[name] = chronos_forecast_progress(pipeline, list(inputs.history.astype(np.float32)), name)
            continue
        pipeline, context_hours = load_chronos(name)
        context = contexts(inputs.cfe, inputs.starts, context_hours)
        quantiles[name] = chronos_forecast_progress(pipeline, context, name)
        shortest = min(len(c) for c in context)
        if shortest < context_hours:
            short.append(f"{name} context only {shortest} h for the first forecast")
    forecasts = {name: q[..., MEDIAN] for name, q in quantiles.items()}
    return Prediction(forecasts, quantiles, note=", ".join(short))

def predict_weather(inputs: RegionInputs, models: list[str]) -> Prediction:
    """The test windows forecast by the chosen models, CHRONOS or CHRONOS_WX, with raw and calibrated quantiles."""
    cfe, weather = inputs.cfe, inputs.weather
    assert weather is not None
    pipeline, context_hours = load_chronos(CHRONOS)
    val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
    val_starts, _, val_actual = utils.make_windows(cfe, val_start, test_start)
    quantiles = chronos_quantiles(pipeline, cfe, weather, inputs.starts, context_hours, models, "test")
    val_quantiles = chronos_quantiles(pipeline, cfe, weather, val_starts, context_hours, models, "validation")
    forecasts = {name: q[..., MEDIAN] for name, q in quantiles.items()}
    for name in forecasts:
        quantiles[name + CALIBRATED] = calibrate_quantiles(val_actual, val_quantiles[name], quantiles[name])
    uncovered = utils.share_without_weather(weather, val_starts)
    return Prediction(forecasts, quantiles, note=f"{len(val_starts)} validation forecasts"
                      + (f", no weather for {uncovered:.1f}% of validation hours" if uncovered else ""))

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    return predict_lags(inputs, models) if inputs.weather is None else predict_weather(inputs, models)
