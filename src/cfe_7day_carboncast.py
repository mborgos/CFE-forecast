from __future__ import annotations
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Sequence, TypedDict
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
import utils
from utils import WeatherRuns, hours_since_epoch

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

# --- Settings ---------------------------------------------------------------------------------
# Modified model of CarbonCast's two tiers (https://github.com/carbonfirst/CarbonCast,
# src/firstTierForecasts.py and src/secondTierForecasts.py), with a 168 h horizon and %CFE as the target.
# - Tier 1, generation of each source (per region and source): Flatten -> Dense 50 -> Dense 34 -> Dense 24.
#   In: the last 24 h of the source and 5 date features; for weather_sources also the GFS forecast of
#   the 24 h to predict. Out: the next 24 h, rolled forward 7 times on its own forecasts.
# - Tier 2, %CFE (per region): Conv1D -> max pooling -> Conv1D -> RepeatVector -> LSTM -> dropout -> Dense 24.
#   In: the last 24 h of %CFE and the date features, and for the 24 h to predict the weather and the
#   tier-1 forecasts of every source. Rolled forward 7 times like tier 1.
# - Tier 2 learns from real tier-1 forecasts: as in CarbonCast, tier 1 is retrained every
#   tier1_block_months on all data before the block (expanding window) and forecasts only that block.
#   Tier 2 is trained on the blocks before the validation period, early-stopped on it and not refitted.
# - "CarbonCast tier 1" is %CFE computed directly from the tier-1 source forecasts.
# - Differences from CarbonCast: 168 h (7 roll-outs of 24 h instead of 4); the batch sizes of
#   configs/carboncast.json instead of 10 (set both to 10 to match it); no day-ahead solar/wind
#   forecasts for day 1; one training run per model instead of 3.
# Hyperparameters in configs/carboncast.json; the settings every model shares at the top of utils.py.
HORIZON_HOURS: int = utils.HORIZON_HOURS        # 168
WINDOW: int = 24                            # CarbonCast: TRAINING_WINDOW_HOURS = MODEL_SLIDING_WINDOW_LEN = 24
N_STEPS: int = HORIZON_HOURS // WINDOW      # 7 roll-outs of 24 h
DATE_NAMES: list[str] = ["hour sin", "hour cos", "year sin", "year cos", "weekend"]   # CarbonCast's addDateTimeFeatures
TWO_TIER, TIER1_ONLY = "CarbonCast", "CarbonCast tier 1"

@dataclass(frozen=True)
class Tier1Config:
    """CarbonCast FIRST_TIER_ANN_MODEL_HYPERPARAMS (batch size: see above)."""
    hidden: tuple[int, ...]
    learning_rate: float
    batch_size: int
    epochs: int
    patience: int

@dataclass(frozen=True)
class Tier2Config:
    """CarbonCast SECOND_TIER_CNN_LSTM_MODEL_HYPERPARAMS (batch size: see above)."""
    filters: tuple[int, ...]
    kernels: tuple[int, ...]
    pool: int
    dropout: float
    learning_rate: float
    min_learning_rate: float
    lr_patience: int                # ReduceLROnPlateau, factor 0.1
    batch_size: int
    epochs: int
    patience: int

@dataclass(frozen=True)
class Config:
    """configs/carboncast.json"""
    weather_delay_hours: int        # as in cfe_7day_tft.py: 0 uses the 00z run of the forecast day
    tier1_block_months: int         # tier 1 is retrained before every block of this many months
    min_tier1_train_months: int     # data tier 1 needs before its first block (CarbonCast: 1 year)
    min_tier2_train_months: int     # tier-1 forecasts tier 2 needs before the validation period
    tier1_val_days: int             # CarbonCast first tier: NUM_VAL_DAYS = 30 (last days of its training data)
    weather_sources: tuple[str, ...]    # tier-1 sources that also get the weather forecast
    tier1: Tier1Config
    tier2: Tier2Config
    seed: int

    @classmethod
    def load(cls, path=None) -> Config:
        return utils.config_from_dict(cls, utils.load_config("carboncast", path), "carboncast")

# --- Data -------------------------------------------------------------------------------------
@dataclass
class Region:
    name: str
    cfe: pd.Series                          # %CFE, every hour
    gen: pd.DataFrame                       # generation (MW) of every source the region has, every hour
    weather: WeatherRuns
    blocks: list[tuple[pd.Timestamp, pd.Timestamp]] = field(default_factory=list)   # tier-1 blocks [start, end), oldest first

    @property
    def hour0(self) -> int:                 # hours since 1970-01-01 of the first row
        return int(hours_since_epoch(self.cfe.index[0]))

    def rows(self, hours: IntArray) -> IntArray:
        return hours - self.hour0

def make_blocks(cfe: pd.Series, cfg: Config) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Tier-1 blocks, oldest first: the test period, the validation period and cfg.tier1_block_months
    blocks before them, back to cfg.min_tier1_train_months after the start of the data."""
    val_start, test_start, test_end = utils.split_dates(cfe)
    earliest = cfe.index[0].ceil("D") + pd.DateOffset(months=cfg.min_tier1_train_months)
    blocks = [(test_start, test_end), (val_start, test_start)]
    end = val_start
    while True:
        start = max(end - pd.DateOffset(months=cfg.tier1_block_months), earliest)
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

def weather_window(w: WeatherRuns, start: IntArray, ahead: IntArray, delay: int) -> NDArray[np.float64]:
    """(n, len(ahead), variable): weather at start + ahead (hours) from the latest run issued at least
    `delay` hours before each start. Hours past a run's 167 h repeat its values 24 h (48, ...) earlier."""
    last = w.first_day + len(w.table) - 1
    run_day = np.clip((start - delay) // 24, w.first_day, last)
    lead = (start - run_day * 24)[:, None] + ahead[None, :]
    over = lead - (HORIZON_HOURS - 1)
    lead = np.clip(np.where(over > 0, lead - 24 * ((over + 23) // 24), lead), 0, HORIZON_HOURS - 1)
    return w.table[(run_day - w.first_day)[:, None], lead]

def weather_scaler(w: WeatherRuns, before_hour: int) -> MinMax:
    """Min-max of the runs issued before before_hour."""
    n = max(1, before_hour // 24 - w.first_day)
    return MinMax.fit(w.table[:n])

# --- Networks ---------------------------------------------------------------------------------
class SourceANN(nn.Module):
    """CarbonCast tier 1: Flatten -> Dense 50 -> Dense 34 -> Dense 24."""
    def __init__(self, n_features: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.n_features = n_features
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(WINDOW * n_features, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], WINDOW))

    def forward(self, x: Tensor) -> Tensor:              # (B, 24, features) -> (B, 24)
        return self.net(x)

class CNNLSTM(nn.Module):
    """CarbonCast tier 2: Conv1D -> MaxPooling1D -> Conv1D -> Flatten -> RepeatVector -> LSTM ->
    Dropout -> Dense, with Keras' layer settings ("same" then "valid" padding, ReLU)."""
    def __init__(self, n_features: int, t2: Tier2Config) -> None:
        super().__init__()
        self.n_features = n_features
        f1, f2 = t2.filters
        k1, k2 = t2.kernels
        self.conv = nn.Sequential(nn.Conv1d(n_features, f1, k1, padding="same"), nn.ReLU(), nn.MaxPool1d(t2.pool),
                                  nn.Conv1d(f1, f2, k2), nn.ReLU(), nn.Flatten())
        n_flat = f2 * (WINDOW // t2.pool - k2 + 1)
        self.lstm = nn.LSTM(n_flat, WINDOW, batch_first=True)
        self.drop = nn.Dropout(t2.dropout)
        self.out = nn.Linear(WINDOW, WINDOW)

    def forward(self, x: Tensor) -> Tensor:              # (B, 24, features) -> (B, 24)
        z = self.conv(x.transpose(1, 2))                 # Conv1d wants (B, channels, time)
        seq, _ = self.lstm(z.unsqueeze(1).repeat(1, WINDOW, 1))
        return self.out(self.drop(seq[:, -1]))

def fit(model: nn.Module, x: FloatArray, y: FloatArray, x_val: FloatArray, y_val: FloatArray, device: torch.device,
        lr: float, batch_size: int, epochs: int, patience: int, reduce_lr: tuple[int, float] | None = None,
        seed: int = 0) -> tuple[nn.Module, int, float]:
    """Train with MSE and Adam, stop when the validation loss has not improved for `patience` epochs
    and return the best model, its epoch and its validation loss (Keras EarlyStopping +
    ModelCheckpoint, and ReduceLROnPlateau(factor 0.1) when reduce_lr = (patience, min_lr))."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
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
    weather: MinMax | None                  # of the weather, for cfg.weather_sources

def tier1_inputs(history: FloatArray, history_hours: IntArray, weather: FloatArray | None) -> FloatArray:
    """(n, 24, 6 or 11): each hour of history (scaled generation, date features), and for weather
    sources the weather of the corresponding hour to predict (CarbonCast puts them side by side)."""
    parts = [history[..., None], date_features(history_hours)]
    if weather is not None:
        parts.append(weather)
    return np.concatenate(parts, axis=-1).astype(np.float32)

def train_source(r: Region, source: str, train_end: pd.Timestamp, device: torch.device, cfg: Config) -> tuple[SourceModel, int]:
    """Tier-1 model of one source on every window whose 24 h to predict end by train_end, early-
    stopped on the windows of the last cfg.tier1_val_days days. Windows start at every hour."""
    end_row = int(r.rows(hours_since_epoch(train_end)))
    values = r.gen[source].to_numpy()
    scale = MinMax.fit(values[:end_row, None])
    v = scale(values[:, None])[:, 0]
    starts = np.arange(WINDOW, end_row - WINDOW + 1)                # row of the first hour to predict
    hist_rows = starts[:, None] + np.arange(-WINDOW, 0)
    hours = r.hour0 + starts
    w_scale = weather_scaler(r.weather, int(hours_since_epoch(train_end))) if source in cfg.weather_sources else None
    wx = w_scale(weather_window(r.weather, hours, np.arange(WINDOW), cfg.weather_delay_hours)) if w_scale else None
    x = tier1_inputs(v[hist_rows], r.hour0 + hist_rows, wx)
    y = v[starts[:, None] + np.arange(WINDOW)]
    val = starts >= end_row - cfg.tier1_val_days * 24
    t1 = cfg.tier1
    net, epoch, _ = fit(SourceANN(x.shape[-1], t1.hidden), x[~val], y[~val], x[val], y[val], device,
                        t1.learning_rate, t1.batch_size, t1.epochs, t1.patience, seed=cfg.seed)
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

def run_tier1(r: Region, device: torch.device, cfg: Config) -> tuple[Tier1Forecasts, dict[str, SourceModel]]:
    """Tier-1 forecasts of every block, and the models of the last block (trained on all data
    before the test period), which make new forecasts."""
    sources = list(r.gen.columns)
    models: dict[str, SourceModel] = {}
    days = [pd.date_range(s, e - pd.Timedelta(days=1), freq="D") for s, e in r.blocks]
    first_day = int(hours_since_epoch(days[0][0])) // 24
    values = np.zeros((sum(map(len, days)), HORIZON_HOURS, len(sources)))
    for (start, end), block_days in zip(r.blocks, days):
        t0 = time.time()
        day_hours = hours_since_epoch(block_days)
        idx = day_hours // 24 - first_day
        epochs = []
        for k, source in enumerate(sources):
            model, epoch = train_source(r, source, start, device, cfg)
            values[idx, :, k] = forecast_source(r, source, model, day_hours, device, cfg.weather_delay_hours)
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
    first_hour, end_hour = int(hours_since_epoch(start)), int(hours_since_epoch(end))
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
    start_hours = hours_since_epoch(starts)
    y_all = sc.cfe(r.cfe.to_numpy()[:, None])[:, 0]
    history = y_all[r.rows(start_hours)[:, None] + np.arange(-WINDOW, 0)]
    out = []
    for j in range(N_STEPS):
        hist_hours = start_hours[:, None] + j * WINDOW + np.arange(-WINDOW, 0)
        x = tier2_inputs(r, f1, sc, history, hist_hours, start_hours // 24, j * WINDOW + np.arange(WINDOW), delay)
        history = apply(net, x, device)
        out.append(history)
    return np.clip(sc.cfe.inverse(np.concatenate(out, axis=1)[..., None])[..., 0], 0, 100)

def run_tier2(r: Region, f1: Tier1Forecasts, device: torch.device, cfg: Config) -> tuple[nn.Module, Tier2Scalers, int]:
    delay, t2 = cfg.weather_delay_hours, cfg.tier2
    val_start, test_start, _ = utils.split_dates(r.cfe)
    first = r.blocks[0][0]
    train_rows = slice(int(r.rows(hours_since_epoch(first))), int(r.rows(hours_since_epoch(val_start))))
    train_days = slice(0, int(hours_since_epoch(val_start)) // 24 - f1.first_day)
    sc = Tier2Scalers(cfe=MinMax.fit(r.cfe.to_numpy()[train_rows, None]),
                      weather=weather_scaler(r.weather, int(hours_since_epoch(val_start))),
                      sources=MinMax.fit(f1.values[train_days]))
    x, y = tier2_windows(r, f1, sc, first, val_start, delay)
    x_val, y_val = tier2_windows(r, f1, sc, val_start, test_start, delay)
    t0 = time.time()
    net, epoch, loss = fit(CNNLSTM(x.shape[-1], t2), x, y, x_val, y_val, device, t2.learning_rate, t2.batch_size, t2.epochs,
                           t2.patience, reduce_lr=(t2.lr_patience, t2.min_learning_rate), seed=cfg.seed)
    print(f"  tier 2: {len(x)} training and {len(x_val)} validation windows, best epoch {epoch}, "
          f"validation RMSE {np.sqrt(loss) * sc.cfe.span[0]:.2f} pp (24 h windows), {time.time() - t0:.0f}s", flush=True)
    return net, sc, epoch

# --- Trained model: train, save, load ---------------------------------------------------------
# Use from Python (main.py runs these from the command line):
#     import cfe_7day_carboncast as cc
#     cfg = cc.Config.load()                            # configs/carboncast.json
#     models = cc.train_model(cfg, ["DE", "PL"])        # or cc.load_model("results/cfe_7day_carboncast/carboncast_models.pt")
#     cc.save_model(models, "my_models.pt")
#     test = cc.test_forecasts(models["DE"])            # the test-period forecasts
#     fc = cc.forecast(models["DE"])                    # the 168 h from the last 00 UTC with data before it
#     fc = cc.forecast(models["DE"], "2026-03-01")      # or from 00 UTC of any day with 24 h of data before it
#     models["DE"] = cc.retrain_tier2(models["DE"], cfg)    # new tier 2 (cfg.tier2) on the saved tier-1 forecasts

SAVE_FORMAT = "cfe_7day_carboncast/2"           # /1 files (no saved settings) are refused

@dataclass
class RegionModel:
    """A trained two-tier model of one region."""
    region: str
    data_period: tuple[pd.Timestamp, pd.Timestamp]   # first and last hour of data it was trained and split on
    cfg: Config                                      # the settings it was trained with
    blocks: list[tuple[pd.Timestamp, pd.Timestamp]]  # tier-1 blocks
    tier1: dict[str, SourceModel]                    # per source, trained on all data before the test period
    tier1_forecasts: Tier1Forecasts                  # the out-of-sample tier-1 forecasts of every block
    tier2: nn.Module
    tier2_scalers: Tier2Scalers
    tier2_epoch: int

    @property
    def sources(self) -> list[str]:
        return self.tier1_forecasts.sources

    @property
    def weather_delay(self) -> int:
        return self.cfg.weather_delay_hours

def region_data(name: str, cfg: Config, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None) -> Region | str:
    """The region's data, with its tier-1 blocks, or the reason it cannot be used."""
    try:
        cfe = utils.load_region(name, None if start is None else str(start), None if end is None else str(end))
    except SystemExit as e:
        return str(e)
    w = utils.load_weather_runs(name)
    if w is None:
        return f"{name}: no weather data (run `python src/data_collection.py weather`)."
    r = Region(name, cfe, utils.load_generation(name, cfe.index), w)
    r.blocks = make_blocks(cfe, cfg)
    val_start = utils.split_dates(cfe)[0]
    first, test_end = r.blocks[0][0], r.blocks[-1][1]
    if first + pd.DateOffset(months=cfg.min_tier2_train_months) > val_start:
        return (f"{name}: the data covers {cfe.index[0]:%Y-%m-%d} to {cfe.index[-1]:%Y-%m-%d}. Tier 1 needs "
                f"{cfg.min_tier1_train_months} months before its first forecasts and tier 2 {cfg.min_tier2_train_months} months of them "
                f"before the {utils.VAL_MONTHS} validation and {utils.TEST_MONTHS} test months.")
    if w.first_day * 24 > hours_since_epoch(first) or (w.first_day + len(w.table)) * 24 < hours_since_epoch(test_end - pd.Timedelta(days=1)):
        return f"{name}: the weather runs do not cover {first:%Y-%m-%d} to {test_end:%Y-%m-%d}."
    return r

def training_data(m: RegionModel) -> Region:
    """The region's data over the period the model was trained on, checked against the model."""
    first, last = m.data_period
    r = region_data(m.region, m.cfg, first, last)
    if isinstance(r, str):
        raise SystemExit(r)
    if r.cfe.index[0] != first or r.cfe.index[-1] != last:
        raise SystemExit(f"{m.region}: the data files no longer cover {first} to {last}, the period the model was trained on.")
    if r.blocks != m.blocks:
        raise SystemExit(f"{m.region}: the tier-1 blocks of the data differ from the model's; were the block settings changed?")
    r.gen = r.gen.reindex(columns=m.sources, fill_value=0.0)
    return r

def train_region(name: str, cfg: Config, start: str | None = None, end: str | None = None, device: str = "cpu") -> RegionModel:
    r = region_data(name, cfg, start, end)
    if isinstance(r, str):
        raise SystemExit(r)
    dev = torch.device(device)
    val_start, test_start, test_end = utils.split_dates(r.cfe)
    print(f"{name}: sources {', '.join(r.gen.columns)}; tier-1 forecasts from {r.blocks[0][0]:%Y-%m-%d}, "
          f"validation from {val_start:%Y-%m-%d}, test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}")
    f1, latest = run_tier1(r, dev, cfg)
    net, sc, epoch = run_tier2(r, f1, dev, cfg)
    return RegionModel(name, (r.cfe.index[0], r.cfe.index[-1]), cfg, r.blocks, latest, f1, net, sc, epoch)

def train_model(cfg: Config, regions: Sequence[str] | None = None, start: str | None = None, end: str | None = None,
                device: str = "cpu") -> dict[str, RegionModel]:
    """Train both tiers for every region given (default: all with enough data)."""
    models: dict[str, RegionModel] = {}
    for name in utils.find_regions(list(regions) if regions else None, weather=True):
        r = region_data(name, cfg, start, end)
        if isinstance(r, str):
            print(f"skipping {r}")
            continue
        t0 = time.time()
        models[name] = train_region(name, cfg, start, end, device)
        print(f"{name}: trained in {(time.time() - t0) / 60:.1f} min", flush=True)
    if not models:
        raise SystemExit("No region has enough generation and weather data.")
    return models

def retrain_tier2(m: RegionModel, cfg: Config, device: str = "cpu") -> RegionModel:
    """A new tier 2, with cfg.tier2 and cfg.seed, on the saved tier-1 forecasts; tier 1 and the rest of
    the model's settings are kept."""
    new_cfg = replace(m.cfg, tier2=cfg.tier2, seed=cfg.seed)
    net, sc, epoch = run_tier2(training_data(m), m.tier1_forecasts, torch.device(device), new_cfg)
    return RegionModel(m.region, m.data_period, new_cfg, m.blocks, m.tier1, m.tier1_forecasts, net, sc, epoch)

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

def save_model(models: dict[str, RegionModel], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, object] = {}
    for name, m in models.items():
        out[name] = dict(
            data_period=[str(m.data_period[0]), str(m.data_period[1])], config=asdict(m.cfg),
            blocks=[[str(a), str(b)] for a, b in m.blocks],
            tier1={s: dict(state=sm.net.state_dict(), n_features=_net_features(sm.net), scale=_scaler(sm.scale), weather=_scaler(sm.weather))
                   for s, sm in m.tier1.items()},
            tier1_forecasts=dict(first_day=m.tier1_forecasts.first_day, sources=m.tier1_forecasts.sources,
                                 values=torch.from_numpy(m.tier1_forecasts.values.astype(np.float32))),
            tier2=dict(state=m.tier2.state_dict(), n_features=_net_features(m.tier2), epoch=m.tier2_epoch,
                       cfe=_scaler(m.tier2_scalers.cfe), weather=_scaler(m.tier2_scalers.weather), sources=_scaler(m.tier2_scalers.sources)))
    torch.save(dict(format=SAVE_FORMAT, regions=out), path)
    print("saved models", utils.shown_path(path))
    return path

def load_model(path: str | Path, device: str = "cpu") -> dict[str, RegionModel]:
    """Models saved by save_model, each with the settings it was trained with (not those of configs/carboncast.json)."""
    dev = torch.device(device)
    ckpt = torch.load(Path(path), map_location=dev)
    if ckpt.get("format") != SAVE_FORMAT:
        raise SystemExit(f"{utils.shown_path(Path(path))} is not a model saved by this version of cfe_7day_carboncast.py; train a new one.")
    models: dict[str, RegionModel] = {}
    for name, d in ckpt["regions"].items():
        cfg = utils.config_from_dict(Config, d["config"], f"saved carboncast model of {name}")
        tier1: dict[str, SourceModel] = {}
        for source, t in d["tier1"].items():
            net = SourceANN(t["n_features"], cfg.tier1.hidden).to(dev)
            net.load_state_dict(t["state"])
            tier1[source] = SourceModel(net.eval(), _required(t["scale"]), _unscaler(t["weather"]))
        t2 = d["tier2"]
        net2 = CNNLSTM(t2["n_features"], cfg.tier2).to(dev)
        net2.load_state_dict(t2["state"])
        f = d["tier1_forecasts"]
        models[name] = RegionModel(
            name, (pd.Timestamp(d["data_period"][0]), pd.Timestamp(d["data_period"][1])), cfg,
            [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in d["blocks"]], tier1,
            Tier1Forecasts(f["first_day"], f["values"].cpu().numpy().astype(np.float64), list(f["sources"])),
            net2.eval(), Tier2Scalers(_required(t2["cfe"]), _required(t2["weather"]), _required(t2["sources"])), t2["epoch"])
    return models

def model_device(m: RegionModel) -> torch.device:
    return next(m.tier2.parameters()).device

# --- Using a trained model: scores and forecasts ----------------------------------------------
class TestForecasts(TypedDict):
    starts: pd.DatetimeIndex        # utils.make_windows of the test period
    history: np.ndarray
    actual: np.ndarray
    forecasts: dict[str, np.ndarray]    # TIER1_ONLY and TWO_TIER, (forecast, hour ahead) %CFE
    sources: list[str]
    gen_actual: np.ndarray          # (forecast, hour ahead, source) MW
    gen_forecast: np.ndarray        # the tier-1 forecasts of the same

def test_forecasts(m: RegionModel) -> TestForecasts:
    """The model's forecasts of the test period, with the saved tier-1 forecasts and tier 2, on the same
    data period as in training so that the test period is the one held out."""
    r = training_data(m)
    starts, history, actual = utils.make_windows(r.cfe)
    f1 = m.tier1_forecasts
    gen_forecast = f1.at(hours_since_epoch(starts) // 24, np.arange(HORIZON_HOURS))
    forecasts = {TIER1_ONLY: cfe_from_sources(gen_forecast, f1.sources),
                 TWO_TIER: forecast_tier2(r, f1, m.tier2_scalers, m.tier2, starts, model_device(m), m.weather_delay)}
    gen_actual = r.gen.to_numpy()[r.rows(hours_since_epoch(starts))[:, None] + np.arange(HORIZON_HOURS)]
    return TestForecasts(starts=starts, history=history, actual=actual, forecasts=forecasts, sources=f1.sources,
                         gen_actual=gen_actual, gen_forecast=gen_forecast)

def forecast(m: RegionModel, start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The 168 h forecast from 00 UTC of `start` (default: the last 00 UTC with all hours before it in
    the data), with all the data in the data folder and the tier-1 models trained before the test
    period. One row per hour: the two-tier %CFE forecast, %CFE from the tier-1 forecasts alone, the
    tier-1 forecast of every source (MW) and, where the data already has it, the actual %CFE."""
    cfe = utils.load_cfe(m.region)
    w = utils.load_weather_runs(m.region)
    if w is None:
        raise SystemExit(f"{m.region}: no weather data (run `python src/data_collection.py weather`).")
    t0 = (cfe.index[-1] + pd.Timedelta(hours=1)).floor("D") if start is None else pd.Timestamp(start)
    if t0 != t0.floor("D"):
        raise SystemExit(f"CarbonCast forecasts start at 00 UTC (like its tier-1 forecasts), not at {t0}.")
    if t0 - pd.Timedelta(hours=WINDOW) < cfe.index[0] or t0 > cfe.index[-1] + pd.Timedelta(hours=1):
        raise SystemExit(f"{m.region}: a forecast from {t0} needs data from {t0 - pd.Timedelta(hours=WINDOW)} to "
                         f"{t0 - pd.Timedelta(hours=1)}; the data covers {cfe.index[0]} to {cfe.index[-1]}.")
    run_day = (int(hours_since_epoch(t0)) - m.weather_delay) // 24
    if not w.first_day <= run_day < w.first_day + len(w.table):
        raise SystemExit(f"{m.region}: a forecast from {t0} needs the GFS run of {pd.Timestamp(run_day * 24, unit='h'):%Y-%m-%d}, "
                         "which is not in the weather file (run `python src/data_collection.py weather`).")
    history = cfe.loc[: t0 - pd.Timedelta(hours=1)]
    r = Region(m.region, history, utils.load_generation(m.region, history.index).reindex(columns=m.sources, fill_value=0.0), w)
    dev, day = model_device(m), np.array([int(hours_since_epoch(t0))], dtype=np.int64)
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
