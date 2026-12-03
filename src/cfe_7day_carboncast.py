from __future__ import annotations
import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from numpy.typing import NDArray
from torch import Tensor, nn
import plots
import utils
import cfe_7day_tft as T

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

# --- Settings ---------------------------------------------------------------------------------
HORIZON_HOURS: int = utils.HORIZON_HOURS        # 168
WINDOW: int = 24                            # CarbonCast: TRAINING_WINDOW_HOURS = MODEL_SLIDING_WINDOW_LEN = 24
N_STEPS: int = HORIZON_HOURS // WINDOW      # 7 roll-outs of 24 h

WEATHER_DELAY_HOURS: int = 0                # as in cfe_7day_tft.py: 0 uses the 00z run of the forecast day
TIER1_BLOCK_MONTHS: int = 6                 # tier 1 is retrained before every block of this many months
MIN_TIER1_TRAIN_MONTHS: int = 12            # data tier 1 needs before its first block (CarbonCast: 1 year)
MIN_TIER2_TRAIN_MONTHS: int = 6             # tier-1 forecasts tier 2 needs before the validation period
TIER1_VAL_DAYS: int = 30                    # CarbonCast first tier: NUM_VAL_DAYS = 30 (last days of its training data)
WEATHER_SOURCES: tuple[str, ...] = ("solar", "wind", "hydro")    # tier-1 sources that also get the weather forecast

TIER1_HIDDEN: tuple[int, int] = (50, 34)
TIER1_LR: float = 0.01
TIER1_BATCH_SIZE: int = 64
TIER1_EPOCHS: int = 100
TIER1_PATIENCE: int = 10

TIER2_FILTERS: tuple[int, int] = (4, 16)
TIER2_KERNELS: tuple[int, int] = (4, 4)
TIER2_POOL: int = 2
TIER2_DROPOUT: float = 0.1
TIER2_LR: float = 0.01
TIER2_MIN_LR: float = 0.001
TIER2_LR_PATIENCE: int = 6                  # ReduceLROnPlateau, factor 0.1
TIER2_BATCH_SIZE: int = 32
TIER2_EPOCHS: int = 100
TIER2_PATIENCE: int = 10

SEED: int = 0
DATE_NAMES: list[str] = ["hour sin", "hour cos", "year sin", "year cos", "weekend"]   # CarbonCast's addDateTimeFeatures

TWO_TIER, TIER1_ONLY = "CarbonCast", "CarbonCast tier 1"
OUT_DIR: Path = utils.RESULTS_DIR / "cfe_7day_carboncast"
OTHER_SCRIPTS: list[str] = ["cfe_7day_baseline", "cfe_7day_weather", "cfe_7day_tft"]   # their last results are shown for comparison
plots.COLORS.setdefault(TWO_TIER, "#0f8a8a")    # one fixed colour per model
plots.COLORS.setdefault(TIER1_ONLY, "#0f8a8a")
plots.LINESTYLES.setdefault(TIER1_ONLY, "--")   # tier 1 alone: same colour, dashed


# --- Data -------------------------------------------------------------------------------------
@dataclass
class Region:
    name: str
    cfe: pd.Series                          # %CFE, every hour
    gen: pd.DataFrame                       # generation (MW) of every source the region has, every hour
    weather: T.WeatherRuns
    blocks: list[tuple[pd.Timestamp, pd.Timestamp]] = field(default_factory=list)   # tier-1 blocks [start, end), oldest first

    @property
    def hour0(self) -> int:                 # hours since 1970-01-01 of the first row
        return int(T.hours_since_epoch(self.cfe.index[0]))

    def rows(self, hours: IntArray) -> IntArray:
        return hours - self.hour0

def load_generation_mw(region: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Generation (MW) of every source with any generation, on index; like utils.load_cfe, hours with
    no generation at all take the previous hour's values."""
    df = pd.read_csv(utils.DATA_DIR / region / f"{region}_lifecycle_emissions.csv", index_col=0, parse_dates=["UTC time"])
    gen = df.set_index("UTC time").drop(columns="carbon_intensity").clip(lower=0).astype(np.float64)
    gen = gen.loc[:, gen.sum() > 0]
    gen[gen.sum(axis=1) == 0] = np.nan
    return gen.ffill().fillna(0).reindex(index).ffill().fillna(0)

def make_blocks(cfe: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Tier-1 blocks, oldest first: the test period, the validation period and TIER1_BLOCK_MONTHS
    blocks before them, back to MIN_TIER1_TRAIN_MONTHS after the start of the data."""
    val_start, test_start, test_end = utils.split_dates(cfe)
    earliest = cfe.index[0].ceil("D") + pd.DateOffset(months=MIN_TIER1_TRAIN_MONTHS)
    blocks = [(test_start, test_end), (val_start, test_start)]
    end = val_start
    while True:
        start = max(end - pd.DateOffset(months=TIER1_BLOCK_MONTHS), earliest)
        if start >= end:
            break
        blocks.append((start, end))
        end = start
    return sorted(blocks)

def date_features(hours: IntArray) -> FloatArray:
    """(..., 5) date features of hours since 1970-01-01, as CarbonCast's addDateTimeFeatures
    (hour of day and time of year as sin/cos, weekend 0/1), mapped to 0-1 like its min-max scaling."""
    hour = 2 * np.pi * (hours % 24) / 24
    year = 2 * np.pi * hours / (365.25 * 24)
    weekend = ((hours // 24 + 3) % 7 >= 5).astype(np.float64)     # 1970-01-01 was a Thursday (weekday 3)
    sincos = (np.stack([np.sin(hour), np.cos(hour), np.sin(year), np.cos(year)], axis=-1) + 1) / 2
    return np.concatenate([sincos, weekend[..., None]], axis=-1).astype(np.float32)

@dataclass
class MinMax:
    """Min-max scaling to 0-1 of the last axis, as CarbonCast's scaleDataset."""
    lo: NDArray[np.float64]
    hi: NDArray[np.float64]

    @classmethod
    def fit(cls, x: NDArray) -> MinMax:
        flat = np.asarray(x, dtype=np.float64).reshape(-1, np.shape(x)[-1])
        return cls(flat.min(axis=0), flat.max(axis=0))

    @property
    def span(self) -> NDArray[np.float64]:
        return np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def __call__(self, x: NDArray) -> FloatArray:
        return ((x - self.lo) / self.span).astype(np.float32)

    def inverse(self, x: NDArray) -> NDArray[np.float64]:
        return x * self.span + self.lo

def weather_window(w: T.WeatherRuns, start: IntArray, ahead: IntArray, delay: int) -> NDArray[np.float64]:
    """(n, len(ahead), variable): weather at start + ahead (hours) from the latest run issued at least
    `delay` hours before each start. Hours past a run's 167 h repeat its values 24 h (48, ...) earlier."""
    last = w.first_day + len(w.table) - 1
    run_day = np.clip((start - delay) // 24, w.first_day, last)
    lead = (start - run_day * 24)[:, None] + ahead[None, :]
    over = lead - (HORIZON_HOURS - 1)
    lead = np.clip(np.where(over > 0, lead - 24 * ((over + 23) // 24), lead), 0, HORIZON_HOURS - 1)
    return w.table[(run_day - w.first_day)[:, None], lead]

def weather_scaler(w: T.WeatherRuns, before_hour: int) -> MinMax:
    """Min-max of the runs issued before before_hour."""
    n = max(1, before_hour // 24 - w.first_day)
    return MinMax.fit(w.table[:n])

# --- Networks ---------------------------------------------------------------------------------
class SourceANN(nn.Module):
    """CarbonCast tier 1: Flatten -> Dense 50 -> Dense 34 -> Dense 24."""
    def __init__(self, n_features: int, hidden: tuple[int, int] = TIER1_HIDDEN) -> None:
        super().__init__()
        self.n_features = n_features
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(WINDOW * n_features, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], WINDOW))

    def forward(self, x: Tensor) -> Tensor:              # (B, 24, features) -> (B, 24)
        return self.net(x)

class CNNLSTM(nn.Module):
    """CarbonCast tier 2: Conv1D -> MaxPooling1D -> Conv1D -> Flatten -> RepeatVector -> LSTM ->
    Dropout -> Dense, with Keras' layer settings ("same" then "valid" padding, ReLU)."""
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.n_features = n_features
        f1, f2 = TIER2_FILTERS
        k1, k2 = TIER2_KERNELS
        self.conv = nn.Sequential(nn.Conv1d(n_features, f1, k1, padding="same"), nn.ReLU(), nn.MaxPool1d(TIER2_POOL),
                                  nn.Conv1d(f1, f2, k2), nn.ReLU(), nn.Flatten())
        n_flat = f2 * (WINDOW // TIER2_POOL - k2 + 1)
        self.lstm = nn.LSTM(n_flat, WINDOW, batch_first=True)
        self.drop = nn.Dropout(TIER2_DROPOUT)
        self.out = nn.Linear(WINDOW, WINDOW)

    def forward(self, x: Tensor) -> Tensor:              # (B, 24, features) -> (B, 24)
        z = self.conv(x.transpose(1, 2))                 # Conv1d wants (B, channels, time)
        seq, _ = self.lstm(z.unsqueeze(1).repeat(1, WINDOW, 1))
        return self.out(self.drop(seq[:, -1]))

def fit(model: nn.Module, x: FloatArray, y: FloatArray, x_val: FloatArray, y_val: FloatArray, device: torch.device,
        lr: float, batch_size: int, epochs: int, patience: int, reduce_lr: tuple[int, float] | None = None) -> tuple[nn.Module, int, float]:
    """Train with MSE and Adam, stop when the validation loss has not improved for `patience` epochs
    and return the best model, its epoch and its validation loss (Keras EarlyStopping +
    ModelCheckpoint, and ReduceLROnPlateau(factor 0.1) when reduce_lr = (patience, min_lr))."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = model.to(device)
    xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    xv, yv = torch.from_numpy(x_val).to(device), torch.from_numpy(y_val).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=reduce_lr[0], min_lr=reduce_lr[1])
             if reduce_lr else None)
    best, best_epoch = float("inf"), 0
    best_state: dict[str, Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(xt), generator=gen).to(device).split(batch_size):
            loss = nn.functional.mse_loss(model(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(sum(nn.functional.mse_loss(model(xv[i]), yv[i], reduction="sum") for i in torch.arange(len(xv), device=device).split(4096)) / yv.numel())
        if sched is not None:
            sched.step(val)
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best

@torch.no_grad()
def apply(model: nn.Module, x: FloatArray, device: torch.device, batch_size: int = 8192) -> FloatArray:
    return np.concatenate([model(torch.from_numpy(x[i:i + batch_size]).to(device)).cpu().numpy()
                           for i in range(0, len(x), batch_size)]) if len(x) else np.zeros((0, WINDOW), np.float32)


# --- Tier 1: generation of each source --------------------------------------------------------
@dataclass
class SourceModel:
    net: nn.Module
    scale: MinMax                           # of the source's generation
    weather: MinMax | None                  # of the weather, for WEATHER_SOURCES

def tier1_inputs(history: FloatArray, history_hours: IntArray, weather: FloatArray | None) -> FloatArray:
    """(n, 24, 6 or 11): each hour of history (scaled generation, date features), and for weather
    sources the weather of the corresponding hour to predict (CarbonCast puts them side by side)."""
    parts = [history[..., None], date_features(history_hours)]
    if weather is not None:
        parts.append(weather)
    return np.concatenate(parts, axis=-1).astype(np.float32)

def train_source(r: Region, source: str, train_end: pd.Timestamp, device: torch.device, delay: int) -> tuple[SourceModel, int]:
    """Tier-1 model of one source on every window whose 24 h to predict end by train_end, early-
    stopped on the windows of the last TIER1_VAL_DAYS days. Windows start at every hour."""
    end_row = int(r.rows(T.hours_since_epoch(train_end)))
    values = r.gen[source].to_numpy()
    scale = MinMax.fit(values[:end_row, None])
    v = scale(values[:, None])[:, 0]
    starts = np.arange(WINDOW, end_row - WINDOW + 1)                # row of the first hour to predict
    hist_rows = starts[:, None] + np.arange(-WINDOW, 0)
    hours = r.hour0 + starts
    w_scale = weather_scaler(r.weather, int(T.hours_since_epoch(train_end))) if source in WEATHER_SOURCES else None
    wx = w_scale(weather_window(r.weather, hours, np.arange(WINDOW), delay)) if w_scale else None
    x = tier1_inputs(v[hist_rows], r.hour0 + hist_rows, wx)
    y = v[starts[:, None] + np.arange(WINDOW)]
    val = starts >= end_row - TIER1_VAL_DAYS * 24
    net, epoch, _ = fit(SourceANN(x.shape[-1]), x[~val], y[~val], x[val], y[val], device,
                        TIER1_LR, TIER1_BATCH_SIZE, TIER1_EPOCHS, TIER1_PATIENCE)
    return SourceModel(net, scale, w_scale), epoch

def forecast_source(r: Region, source: str, m: SourceModel, day_starts: IntArray, device: torch.device, delay: int) -> NDArray[np.float64]:
    """(day, 168) generation forecast (MW) from 00 UTC of each day (hours since 1970-01-01), rolled
    forward 24 h at a time on its own forecasts, as CarbonCast's getDayAheadForecasts."""
    v = m.scale(r.gen[source].to_numpy()[:, None])[:, 0]
    rows = r.rows(day_starts)
    history = v[rows[:, None] + np.arange(-WINDOW, 0)]
    out = []
    for j in range(N_STEPS):
        hist_hours = day_starts[:, None] + j * WINDOW + np.arange(-WINDOW, 0)
        wx = m.weather(weather_window(r.weather, day_starts, j * WINDOW + np.arange(WINDOW), delay)) if m.weather else None
        history = apply(m.net, tier1_inputs(history, hist_hours, wx), device)
        out.append(history)
    return np.clip(m.scale.inverse(np.concatenate(out, axis=1)[..., None])[..., 0], 0, None)

@dataclass
class Tier1Forecasts:
    first_day: int                          # days since 1970-01-01 of the first forecast
    values: NDArray[np.float64]             # (day, 168, source) MW, one forecast from 00 UTC of every day of the blocks
    sources: list[str]

    def at(self, start_day: IntArray, ahead: IntArray) -> NDArray[np.float64]:
        """(n, len(ahead), source): the forecast made on start_day for ahead hours after its 00 UTC."""
        return self.values[(start_day - self.first_day)[:, None], ahead[None, :]]

def run_tier1(r: Region, device: torch.device, delay: int) -> tuple[Tier1Forecasts, dict[str, SourceModel]]:
    """Tier-1 forecasts of every block, and the models of the last block (trained on all data
    before the test period), which make new forecasts."""
    sources = list(r.gen.columns)
    models: dict[str, SourceModel] = {}
    days = [pd.date_range(s, e - pd.Timedelta(days=1), freq="D") for s, e in r.blocks]
    first_day = int(T.hours_since_epoch(days[0][0])) // 24
    values = np.zeros((sum(map(len, days)), HORIZON_HOURS, len(sources)))
    for (start, end), block_days in zip(r.blocks, days):
        t0 = time.time()
        day_hours = T.hours_since_epoch(block_days)
        idx = day_hours // 24 - first_day
        epochs = []
        for k, source in enumerate(sources):
            model, epoch = train_source(r, source, start, device, delay)
            values[idx, :, k] = forecast_source(r, source, model, day_hours, device, delay)
            epochs.append(epoch)
            models[source] = model
        print(f"  tier 1, block {start:%Y-%m-%d} to {end - pd.Timedelta(days=1):%Y-%m-%d}: {len(sources)} sources "
              f"trained on data before {start:%Y-%m-%d} (best epochs {epochs}), {time.time() - t0:.0f}s", flush=True)
    return Tier1Forecasts(first_day, values, sources), models

def cfe_from_sources(gen: NDArray[np.float64], sources: list[str]) -> NDArray[np.float64]:
    """%CFE of generation (..., source), as utils.load_cfe."""
    clean = np.isin(sources, utils.CFE_SOURCES)
    total = gen.sum(axis=-1)
    return np.where(total > 0, gen[..., clean].sum(axis=-1) / np.where(total > 0, total, 1) * 100, 0.0)

# --- Tier 2: %CFE -----------------------------------------------------------------------------
@dataclass
class Tier2Scalers:
    cfe: MinMax
    weather: MinMax
    sources: MinMax

def tier2_inputs(r: Region, f1: Tier1Forecasts, sc: Tier2Scalers, history: FloatArray, history_hours: IntArray,
                 start_day: IntArray, ahead: IntArray, delay: int) -> FloatArray:
    """(n, 24, 6 + 5 + sources): each hour of history (scaled %CFE, date features) side by side with
    the weather and tier-1 forecasts, made on start_day, of the corresponding hour to predict."""
    wx = sc.weather(weather_window(r.weather, start_day * 24, ahead, delay))
    src = sc.sources(f1.at(start_day, ahead))
    return np.concatenate([history[..., None], date_features(history_hours), wx, src], axis=-1).astype(np.float32)

def tier2_windows(r: Region, f1: Tier1Forecasts, sc: Tier2Scalers, start: pd.Timestamp, end: pd.Timestamp,
                          delay: int) -> tuple[FloatArray, FloatArray]:
    """Training windows of tier 2, one per hour, as CarbonCast's manipulateTrainingDataShape: the
    24 h to predict start in [start, end - 24 h], and their weather and tier-1 forecasts are those
    made at 00 UTC of their first day (a window starting at hour h uses hours h .. h + 23 of them).
    Built one hour of day at a time."""
    y_all = sc.cfe(r.cfe.to_numpy()[:, None])[:, 0]
    first_hour, end_hour = int(T.hours_since_epoch(start)), int(T.hours_since_epoch(end))
    xs, ys = [], []
    for h in range(24):
        hours = np.arange(first_hour + (h - first_hour) % 24, end_hour - WINDOW + 1, 24)
        if not len(hours):
            continue
        rows = r.rows(hours)
        hist_rows = rows[:, None] + np.arange(-WINDOW, 0)
        xs.append(tier2_inputs(r, f1, sc, y_all[hist_rows], r.hour0 + hist_rows, hours // 24, h + np.arange(WINDOW), delay))
        ys.append(y_all[rows[:, None] + np.arange(WINDOW)])
    return np.concatenate(xs), np.concatenate(ys)

def forecast_tier2(r: Region, f1: Tier1Forecasts, sc: Tier2Scalers, net: nn.Module, starts: pd.DatetimeIndex,
                   device: torch.device, delay: int) -> NDArray[np.float64]:
    """(forecast, 168) %CFE from each start (00 UTC), rolled forward 24 h at a time on its own
    forecasts, as CarbonCast's getDayAheadForecasts."""
    start_hours = T.hours_since_epoch(starts)
    y_all = sc.cfe(r.cfe.to_numpy()[:, None])[:, 0]
    history = y_all[r.rows(start_hours)[:, None] + np.arange(-WINDOW, 0)]
    out = []
    for j in range(N_STEPS):
        hist_hours = start_hours[:, None] + j * WINDOW + np.arange(-WINDOW, 0)
        x = tier2_inputs(r, f1, sc, history, hist_hours, start_hours // 24, j * WINDOW + np.arange(WINDOW), delay)
        history = apply(net, x, device)
        out.append(history)
    return np.clip(sc.cfe.inverse(np.concatenate(out, axis=1)[..., None])[..., 0], 0, 100)

def run_tier2(r: Region, f1: Tier1Forecasts, device: torch.device, delay: int) -> tuple[nn.Module, Tier2Scalers, int]:
    val_start, test_start, _ = utils.split_dates(r.cfe)
    first = r.blocks[0][0]
    train_rows = slice(int(r.rows(T.hours_since_epoch(first))), int(r.rows(T.hours_since_epoch(val_start))))
    train_days = slice(0, int(T.hours_since_epoch(val_start)) // 24 - f1.first_day)
    sc = Tier2Scalers(cfe=MinMax.fit(r.cfe.to_numpy()[train_rows, None]),
                      weather=weather_scaler(r.weather, int(T.hours_since_epoch(val_start))),
                      sources=MinMax.fit(f1.values[train_days]))
    x, y = tier2_windows(r, f1, sc, first, val_start, delay)
    x_val, y_val = tier2_windows(r, f1, sc, val_start, test_start, delay)
    t0 = time.time()
    net, epoch, loss = fit(CNNLSTM(x.shape[-1]), x, y, x_val, y_val, device, TIER2_LR, TIER2_BATCH_SIZE, TIER2_EPOCHS,
                           TIER2_PATIENCE, reduce_lr=(TIER2_LR_PATIENCE, TIER2_MIN_LR))
    print(f"  tier 2: {len(x)} training and {len(x_val)} validation windows, best epoch {epoch}, "
          f"validation RMSE {np.sqrt(loss) * sc.cfe.span[0]:.2f} pp (24 h windows), {time.time() - t0:.0f}s", flush=True)
    return net, sc, epoch

# --- Scores and report ------------------------------------------------------------------------
def score_sources(actual: NDArray[np.float64], forecast: NDArray[np.float64], sources: list[str]) -> pd.DataFrame:
    """MAE (MW) and MAE relative to mean generation (%) of every source, by forecast day."""
    err = np.abs(forecast - actual).reshape(len(actual), utils.HORIZON_DAYS, 24, len(sources))
    mean = np.maximum(actual.mean(axis=(0, 1)), 1e-9)
    rows = {}
    for k, s in enumerate(sources):
        mae = [err[:, d, :, k].mean() for d in range(utils.HORIZON_DAYS)] + [err[..., k].mean()]
        rows[(s, "MAE (MW)")] = mae
        rows[(s, "MAE / mean generation (%)")] = list(np.array(mae) / mean[k] * 100)
    return pd.DataFrame(rows, index=utils.DAY_LABELS).T.rename_axis(["source", "metric"])

def report(scores: dict[str, pd.DataFrame], source_scores: dict[str, pd.DataFrame], mean_cfe: dict[str, float]) -> None:
    models = list(utils.NAIVE) + [TIER1_ONLY, TWO_TIER]
    all_scores = pd.concat(scores, names=["region"])
    all_mae = all_scores.xs("MAE", level="metric")
    best_naive = utils.best_naive(all_mae)

    if utils.SPECIAL_REGION in scores:
        by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], models], names=["metric", "model"])
        utils.show(f"{utils.SPECIAL_REGION}: scores by forecast day (pp)", all_scores.loc[utils.SPECIAL_REGION].swaplevel().reindex(by_metric))

    summary = utils.summary_table(all_mae, models, [TIER1_ONLY, TWO_TIER], mean_cfe)
    others, sources = T.other_results(OTHER_SCRIPTS, exclude=models)
    for name in others.columns:
        summary[name] = others[name].reindex(summary.index)
    utils.show("All regions: MAE over the 7-day window (pp)", summary)
    for line in sources:
        print(f"({line}, the script's last run; comparable only if it used the same data period)")
    for name in (TIER1_ONLY, TWO_TIER):
        utils.show(f"All regions: {name} against best naive by forecast day (%)",
               (all_mae.xs(name, level="model") / best_naive - 1) * 100, decimals=1)
    utils.show("All regions: MAE by forecast day (pp)", all_mae)
    src = pd.concat(source_scores, names=["region"])
    utils.show("Tier 1: error of the source forecasts over the 7-day window", src["all"].unstack("metric"), decimals=1)

    print()
    save(plots.plot_regions(summary, models + [m for m in others.columns if m in plots.COLORS]), "all_regions_mae.png")
    utils.save_table(all_scores.round(4), OUT_DIR / "scores_by_day.csv")
    utils.save_table(src.round(4), OUT_DIR / "tier1_scores_by_day.csv")

def save(fig: Figure, name: str) -> None:
    plots.save_figure(fig, OUT_DIR / name)

# --- Trained model: train, save, load ---------------------------------------------------------
# Use from Python:
#     import cfe_7day_carboncast as cc
#     models = cc.train_model(["DE", "PL"])         # or cc.load_model("results/cfe_7day_carboncast/carboncast_models.pt")
#     cc.save_model(models, "my_models.pt")
#     scores = cc.evaluate(models)                  # test-period scores, as after training
#     fc = cc.forecast(models["DE"])                # the 168 h from the last 00 UTC with data before it
#     fc = cc.forecast(models["DE"], "2026-03-01")  # or from 00 UTC of any day with 24 h of data before it
#     models["DE"] = cc.retrain_tier2(models["DE"]) # new tier 2 on the saved tier-1 forecasts
# or from the command line: python src/cfe_7day_carboncast.py train | evaluate | forecast | retrain-tier2 (see --help).

DEFAULT_MODEL: Path = OUT_DIR / "carboncast_models.pt"
SAVE_FORMAT = "cfe_7day_carboncast/1"
SAVED_SETTINGS: dict[str, object] = dict(window=WINDOW, horizon=HORIZON_HOURS, tier1_hidden=list(TIER1_HIDDEN),
                                         tier2_filters=list(TIER2_FILTERS), tier2_kernels=list(TIER2_KERNELS), tier2_pool=TIER2_POOL,
                                         weather_sources=list(WEATHER_SOURCES), cfe_sources=list(utils.CFE_SOURCES))

@dataclass
class RegionModel:
    """A trained two-tier model of one region."""
    region: str
    data_period: tuple[pd.Timestamp, pd.Timestamp]   # first and last hour of data it was trained and split on
    weather_delay: int
    blocks: list[tuple[pd.Timestamp, pd.Timestamp]]  # tier-1 blocks
    tier1: dict[str, SourceModel]                    # per source, trained on all data before the test period
    tier1_forecasts: Tier1Forecasts                  # the out-of-sample tier-1 forecasts of every block
    tier2: nn.Module
    tier2_scalers: Tier2Scalers
    tier2_epoch: int

    @property
    def sources(self) -> list[str]:
        return self.tier1_forecasts.sources

def region_data(name: str, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None) -> Region | str:
    """The region's data, with its tier-1 blocks, or the reason it cannot be used."""
    try:
        cfe = utils.load_region(name, None if start is None else str(start), None if end is None else str(end))
    except SystemExit as e:
        return str(e)
    w = T.load_weather(name)
    if w is None:
        return f"{name}: no weather data (run `python src/data_collection.py weather`)."
    r = Region(name, cfe, load_generation_mw(name, cfe.index), w)
    r.blocks = make_blocks(cfe)
    val_start = utils.split_dates(cfe)[0]
    first, test_end = r.blocks[0][0], r.blocks[-1][1]
    if first + pd.DateOffset(months=MIN_TIER2_TRAIN_MONTHS) > val_start:
        return (f"{name}: the data covers {cfe.index[0]:%Y-%m-%d} to {cfe.index[-1]:%Y-%m-%d}. Tier 1 needs "
                f"{MIN_TIER1_TRAIN_MONTHS} months before its first forecasts and tier 2 {MIN_TIER2_TRAIN_MONTHS} months of them "
                f"before the {utils.VAL_MONTHS} validation and {utils.TEST_MONTHS} test months.")
    if w.first_day * 24 > T.hours_since_epoch(first) or (w.first_day + len(w.table)) * 24 < T.hours_since_epoch(test_end - pd.Timedelta(days=1)):
        return f"{name}: the weather runs do not cover {first:%Y-%m-%d} to {test_end:%Y-%m-%d}."
    return r

def training_data(m: RegionModel) -> Region:
    """The region's data over the period the model was trained on, checked against the model."""
    first, last = m.data_period
    r = region_data(m.region, first, last)
    if isinstance(r, str):
        raise SystemExit(r)
    if r.cfe.index[0] != first or r.cfe.index[-1] != last:
        raise SystemExit(f"{m.region}: the data files no longer cover {first} to {last}, the period the model was trained on.")
    if r.blocks != m.blocks:
        raise SystemExit(f"{m.region}: the tier-1 blocks of the data differ from the model's; were the block settings changed?")
    r.gen = r.gen.reindex(columns=m.sources, fill_value=0.0)
    return r

def train_region(name: str, start: str | None = None, end: str | None = None, device: str = "cpu",
                 weather_delay: int = WEATHER_DELAY_HOURS) -> RegionModel:
    r = region_data(name, start, end)
    if isinstance(r, str):
        raise SystemExit(r)
    dev = torch.device(device)
    val_start, test_start, test_end = utils.split_dates(r.cfe)
    print(f"{name}: sources {', '.join(r.gen.columns)}; tier-1 forecasts from {r.blocks[0][0]:%Y-%m-%d}, "
          f"validation from {val_start:%Y-%m-%d}, test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}")
    f1, latest = run_tier1(r, dev, weather_delay)
    net, sc, epoch = run_tier2(r, f1, dev, weather_delay)
    return RegionModel(name, (r.cfe.index[0], r.cfe.index[-1]), weather_delay, r.blocks, latest, f1, net, sc, epoch)

def train_model(regions: Sequence[str] | None = None, start: str | None = None, end: str | None = None, device: str = "cpu",
                weather_delay: int = WEATHER_DELAY_HOURS) -> dict[str, RegionModel]:
    """Train both tiers for every region given (default: all with enough data)."""
    models: dict[str, RegionModel] = {}
    for name in utils.find_regions(list(regions) if regions else None, weather=True):
        r = region_data(name, start, end)
        if isinstance(r, str):
            print(f"skipping {r}")
            continue
        t0 = time.time()
        models[name] = train_region(name, start, end, device, weather_delay)
        print(f"{name}: trained in {(time.time() - t0) / 60:.1f} min", flush=True)
    if not models:
        raise SystemExit("No region has enough generation and weather data.")
    return models

def retrain_tier2(m: RegionModel, device: str = "cpu") -> RegionModel:
    """A new tier 2 on the saved tier-1 forecasts (e.g. after changing the TIER2_ settings); tier 1 is kept."""
    net, sc, epoch = run_tier2(training_data(m), m.tier1_forecasts, torch.device(device), m.weather_delay)
    return RegionModel(m.region, m.data_period, m.weather_delay, m.blocks, m.tier1, m.tier1_forecasts, net, sc, epoch)

def _scaler(s: MinMax | None) -> tuple[list[float], list[float]] | None:
    return None if s is None else (s.lo.tolist(), s.hi.tolist())

def _unscaler(t: tuple[list[float], list[float]] | None) -> MinMax | None:
    return None if t is None else MinMax(np.array(t[0]), np.array(t[1]))

def _required(t: tuple[list[float], list[float]] | None) -> MinMax:
    if t is None:
        raise SystemExit("The models file is incomplete (a scaler is missing); train new models.")
    return MinMax(np.array(t[0]), np.array(t[1]))

def _net_features(net: nn.Module) -> int:
    return int(net.n_features)

def save_model(models: dict[str, RegionModel], path: str | Path = DEFAULT_MODEL) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, object] = {}
    for name, m in models.items():
        out[name] = dict(
            data_period=[str(m.data_period[0]), str(m.data_period[1])], weather_delay=m.weather_delay,
            blocks=[[str(a), str(b)] for a, b in m.blocks],
            tier1={s: dict(state=sm.net.state_dict(), n_features=_net_features(sm.net), scale=_scaler(sm.scale), weather=_scaler(sm.weather))
                   for s, sm in m.tier1.items()},
            tier1_forecasts=dict(first_day=m.tier1_forecasts.first_day, sources=m.tier1_forecasts.sources,
                                 values=torch.from_numpy(m.tier1_forecasts.values.astype(np.float32))),
            tier2=dict(state=m.tier2.state_dict(), n_features=_net_features(m.tier2), epoch=m.tier2_epoch,
                       cfe=_scaler(m.tier2_scalers.cfe), weather=_scaler(m.tier2_scalers.weather), sources=_scaler(m.tier2_scalers.sources)))
    torch.save(dict(format=SAVE_FORMAT, settings=SAVED_SETTINGS, regions=out), path)
    print("saved models", utils.shown_path(path))
    return path

def load_model(path: str | Path = DEFAULT_MODEL, device: str = "cpu") -> dict[str, RegionModel]:
    dev = torch.device(device)
    ckpt = torch.load(Path(path), map_location=dev)
    if ckpt.get("format") != SAVE_FORMAT:
        raise SystemExit(f"{path} is not a model saved by this version of cfe_7day_carboncast.py; train a new one.")
    if ckpt["settings"] != SAVED_SETTINGS:
        raise SystemExit(f"{path} was trained with other network settings than this script now has: {ckpt['settings']}")
    models: dict[str, RegionModel] = {}
    for name, d in ckpt["regions"].items():
        tier1: dict[str, SourceModel] = {}
        for source, t in d["tier1"].items():
            net = SourceANN(t["n_features"]).to(dev)
            net.load_state_dict(t["state"])
            tier1[source] = SourceModel(net.eval(), _required(t["scale"]), _unscaler(t["weather"]))
        t2 = d["tier2"]
        net2 = CNNLSTM(t2["n_features"]).to(dev)
        net2.load_state_dict(t2["state"])
        f = d["tier1_forecasts"]
        models[name] = RegionModel(
            name, (pd.Timestamp(d["data_period"][0]), pd.Timestamp(d["data_period"][1])), d["weather_delay"],
            [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in d["blocks"]], tier1,
            Tier1Forecasts(f["first_day"], f["values"].cpu().numpy().astype(np.float64), list(f["sources"])),
            net2.eval(), Tier2Scalers(_required(t2["cfe"]), _required(t2["weather"]), _required(t2["sources"])), t2["epoch"])
    return models

def model_device(m: RegionModel) -> torch.device:
    return next(m.tier2.parameters()).device

# --- Using a trained model: scores and forecasts ----------------------------------------------
def evaluate(models: dict[str, RegionModel], regions: Sequence[str] | None = None, save_forecasts: bool = False) -> pd.DataFrame:
    """Score the models on the test period of each region (default: all), with the saved tier-1
    forecasts and tier 2, on the same data period as in training. Writes the tables, figures and
    CSVs of results/cfe_7day_carboncast/ and returns the scores."""
    names = list(regions) if regions else list(models)
    unknown = [r for r in names if r not in models]
    if unknown:
        raise SystemExit(f"No model for {', '.join(unknown)}; there are models for {', '.join(models)}.")
    plots.setup()
    (OUT_DIR / "forecasts" if save_forecasts else OUT_DIR).mkdir(parents=True, exist_ok=True)
    scores: dict[str, pd.DataFrame] = {}
    source_scores: dict[str, pd.DataFrame] = {}
    mean_cfe: dict[str, float] = {}
    for name in names:
        m = models[name]
        r = training_data(m)
        starts, history, actual = utils.make_windows(r.cfe)
        start_days = T.hours_since_epoch(starts) // 24
        f1 = m.tier1_forecasts
        gen_forecast = f1.at(start_days, np.arange(HORIZON_HOURS))
        forecasts: dict[str, NDArray] = {n: f(history) for n, f in utils.NAIVE.items()}
        forecasts[TIER1_ONLY] = cfe_from_sources(gen_forecast, f1.sources)
        forecasts[TWO_TIER] = forecast_tier2(r, f1, m.tier2_scalers, m.tier2, starts, model_device(m), m.weather_delay)
        scores[name] = pd.concat({n: utils.score(actual, f) for n, f in forecasts.items()}, names=["model", "metric"])
        gen_actual = r.gen.to_numpy()[r.rows(T.hours_since_epoch(starts))[:, None] + np.arange(HORIZON_HOURS)]
        source_scores[name] = score_sources(gen_actual, gen_forecast, f1.sources)
        mean_cfe[name] = float(actual.mean())
        if save_forecasts:
            utils.forecast_table(starts, actual, forecasts).to_csv(OUT_DIR / "forecasts" / f"{name}_forecasts.csv", index=False, float_format="%.3f")
            table = utils.forecast_table(starts, actual, {})
            for k, s in enumerate(f1.sources):
                table[f"{s} actual (MW)"] = gen_actual[..., k].ravel()
                table[f"{s} forecast (MW)"] = gen_forecast[..., k].ravel()
            table.to_csv(OUT_DIR / "forecasts" / f"{name}_tier1_forecasts.csv", index=False, float_format="%.2f")
        print(f"{name}: {len(starts)} test forecasts, MAE {scores[name].loc[(TWO_TIER, 'MAE'), 'all']:.2f} pp "
              f"(tier 1 only {scores[name].loc[(TIER1_ONLY, 'MAE'), 'all']:.2f})")
        if name == utils.SPECIAL_REGION:
            save(plots.plot_example(name, starts, history, actual, forecasts), f"{name}_example_forecast.png")
            save(plots.plot_error_by_hour(name, actual, forecasts, starts), f"{name}_error_by_hour.png")
    report(scores, source_scores, mean_cfe)
    return pd.concat(scores, names=["region"])

def forecast(m: RegionModel, start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The 168 h forecast from 00 UTC of `start` (default: the last 00 UTC with all hours before it in
    the data), with all the data in the data folder and the tier-1 models trained before the test
    period. One row per hour: the two-tier %CFE forecast, %CFE from the tier-1 forecasts alone, the
    tier-1 forecast of every source (MW) and, where the data already has it, the actual %CFE."""
    cfe = utils.load_cfe(m.region)
    w = T.load_weather(m.region)
    if w is None:
        raise SystemExit(f"{m.region}: no weather data (run `python src/data_collection.py weather`).")
    t0 = (cfe.index[-1] + pd.Timedelta(hours=1)).floor("D") if start is None else pd.Timestamp(start)
    if t0 != t0.floor("D"):
        raise SystemExit(f"CarbonCast forecasts start at 00 UTC (like its tier-1 forecasts), not at {t0}.")
    if t0 - pd.Timedelta(hours=WINDOW) < cfe.index[0] or t0 > cfe.index[-1] + pd.Timedelta(hours=1):
        raise SystemExit(f"{m.region}: a forecast from {t0} needs data from {t0 - pd.Timedelta(hours=WINDOW)} to "
                         f"{t0 - pd.Timedelta(hours=1)}; the data covers {cfe.index[0]} to {cfe.index[-1]}.")
    run_day = (int(T.hours_since_epoch(t0)) - m.weather_delay) // 24
    if not w.first_day <= run_day < w.first_day + len(w.table):
        raise SystemExit(f"{m.region}: a forecast from {t0} needs the GFS run of {pd.Timestamp(run_day * 24, unit='h'):%Y-%m-%d}, "
                         "which is not in the weather file (run `python src/data_collection.py weather`).")
    history = cfe.loc[: t0 - pd.Timedelta(hours=1)]
    r = Region(m.region, history, load_generation_mw(m.region, history.index).reindex(columns=m.sources, fill_value=0.0), w)
    dev, day = model_device(m), np.array([int(T.hours_since_epoch(t0))], dtype=np.int64)
    values = np.stack([forecast_source(r, s, m.tier1[s], day, dev, m.weather_delay)[0] for s in m.sources], axis=-1)
    f1 = Tier1Forecasts(int(day[0]) // 24, values[None], m.sources)
    times = pd.date_range(t0, periods=HORIZON_HOURS, freq="h")
    table = pd.DataFrame({"hours ahead": np.arange(1, HORIZON_HOURS + 1),
                          "forecast": forecast_tier2(r, f1, m.tier2_scalers, m.tier2, pd.DatetimeIndex([t0]), dev, m.weather_delay)[0],
                          "tier 1 only": cfe_from_sources(values, m.sources),
                          "actual": cfe.reindex(times).to_numpy()}, index=times)
    for k, s in enumerate(m.sources):
        table[f"{s} forecast (MW)"] = values[:, k]
    return table.rename_axis("target time")

# --- Command line -----------------------------------------------------------------------------
COMMANDS = ("train", "evaluate", "forecast", "retrain-tier2")

def parse_settings(argv: Sequence[str] | None = None) -> argparse.Namespace:
    def date(text: str) -> str:
        pd.Timestamp(text)                  # fails on anything that is not a date
        return text
    p = argparse.ArgumentParser(description="Two-tier CarbonCast (source generation, then %CFE) for 7-day forecasts of hourly %CFE. "
                                            "Commands: train (default), evaluate, forecast, retrain-tier2; `COMMAND --help` for each.")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train both tiers, save the models and score them on the test periods")
    t.add_argument("--regions", nargs="+", metavar="REGION", help="regions to train and score (default: every region with enough generation and weather data).")
    t.add_argument("--start", type=date, metavar="DATE", help="first day of data to use (default: the first day available)")
    t.add_argument("--end", type=date, metavar="DATE", help="last day of data to use, included (default: the last day available)")
    t.add_argument("--weather-delay", type=int, default=WEATHER_DELAY_HOURS, metavar="HOURS",
                   help=f"use only GFS runs issued at least this many hours before the forecast start (default: {WEATHER_DELAY_HOURS})")
    t.add_argument("--no-evaluate", action="store_true", help="only train and save the models")
    e = sub.add_parser("evaluate", help="score saved models on the test periods they held out, without training")
    f = sub.add_parser("forecast", help="forecast the next 168 h of one region with a saved model")
    f.add_argument("region")
    f.add_argument("--at", type=date, metavar="DAY", help="forecast start, 00 UTC of a day (default: the last 00 UTC with all hours before it in the data)")
    f.add_argument("--out", metavar="CSV", help="where to save the forecast (default: results/cfe_7day_carboncast/forecasts/<REGION>_forecast_<DAY>.csv)")
    t2 = sub.add_parser("retrain-tier2", help="retrain tier 2 of saved models on their saved tier-1 forecasts, save and score them")
    t2.add_argument("--out", metavar="PATH", help="where to save the new models (default: overwrite --model)")
    for q in (e, t2):
        q.add_argument("--regions", nargs="+", metavar="REGION", help="regions (default: every region of the saved models)")
    for q in (t, e, f, t2):
        q.add_argument("--model", default=str(DEFAULT_MODEL), metavar="PATH", help=f"models file to save or load (default: {utils.shown_path(DEFAULT_MODEL)})")
        q.add_argument("--device", default="cpu", help="cpu, cuda, mps, ... (default: cpu; the networks are small)")
    for q in (t, e, t2):
        q.add_argument("--save-forecasts", action="store_true",
                       help="save every test forecast to forecasts/<REGION>_forecasts.csv, and the tier-1 source forecasts to forecasts/<REGION>_tier1_forecasts.csv")
    argv = list(argv) if argv is not None else sys.argv[1:]
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help")):
        argv = ["train"] + argv             # no command: train
    s = p.parse_args(argv)
    if s.command == "train" and s.start and s.end and pd.Timestamp(s.start) > pd.Timestamp(s.end):
        p.error("--start must not be after --end")
    return s

def main(argv: Sequence[str] | None = None) -> None:
    s = parse_settings(argv)
    if s.command == "train":
        models = train_model(s.regions, s.start, s.end, s.device, s.weather_delay)
        save_model(models, s.model)
        if not s.no_evaluate:
            evaluate(models, save_forecasts=s.save_forecasts)
    elif s.command == "evaluate":
        evaluate(load_model(s.model, s.device), s.regions, save_forecasts=s.save_forecasts)
    elif s.command == "retrain-tier2":
        models = load_model(s.model, s.device)
        for name in s.regions or list(models):
            if name not in models:
                raise SystemExit(f"No model for {name}; there are models for {', '.join(models)}.")
            models[name] = retrain_tier2(models[name], s.device)
        save_model(models, s.out or s.model)
        evaluate(models, s.regions, save_forecasts=s.save_forecasts)
    else:
        models = load_model(s.model, s.device)
        if s.region not in models:
            raise SystemExit(f"No model for {s.region}; there are models for {', '.join(models)}.")
        table = forecast(models[s.region], s.at)
        out = Path(s.out) if s.out else OUT_DIR / "forecasts" / f"{s.region}_forecast_{table.index[0]:%Y%m%d}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, float_format="%.3f")
        daily = table.groupby((table["hours ahead"] - 1) // 24 + 1)[["forecast", "tier 1 only", "actual"]].mean().rename_axis("day")
        utils.show(f"{s.region}: forecast from {table.index[0]} (daily mean %CFE)", daily, decimals=1)
        print("saved", utils.shown_path(out))

if __name__ == "__main__":
    main()
