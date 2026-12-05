from __future__ import annotations
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, TypedDict
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
import utils
from utils import WeatherRuns, hours_since_epoch

F = nn.functional
FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

# --- Settings ---------------------------------------------------------------------------------
# The Temporal Fusion Transformer (Lim et al., 2021), in plain PyTorch below.
# - In, as in CarbonCast: the past 168 h of generation (the share of each source and %CFE), the GFS
#   weather forecast of the next 168 h (utils.load_weather_runs), the calendar of every hour, and the
#   region: one model is trained for all regions together.
# - Out: for each of the next 168 hours, the QUANTILES of %CFE. The network predicts the change from
#   the 7-day mean (utils.mean_7d, the mean of the same hour of day over the past 7 days), as XGBoost
#   does, so that it follows the recent level instead of the levels of past years; the 7-day mean is
#   also one of its future inputs. The forecast is the 7-day mean plus that change, clipped to 0-100
#   and sorted so the quantiles do not cross. The median is the forecast.
# - Training: pinball loss, early stopping on the validation period, then (refit) training + validation
#   again for the best number of epochs.
# - Weather timing: a forecast starting at 00 UTC uses that day's 00 UTC run (weather_delay_hours = 0,
#   as CarbonCast and XGBoost + weather). Hours past a run's last lead repeat its values 24 h earlier.
# Hyperparameters in configs/tft.json; the settings every model shares at the top of utils.py.
HORIZON_HOURS: int = utils.HORIZON_HOURS        # 168 hours to predict
HISTORY_HOURS: int = utils.HISTORY_HOURS        # 168 hours of past generation
QUANTILES: list[float] = utils.QUANTILES        # [0.1, 0.5, 0.9]
MEDIAN: int = QUANTILES.index(0.5)

@dataclass(frozen=True)
class Config:
    """configs/tft.json"""
    # 0: a forecast starting at 00 UTC uses that day's 00z GFS run (as CarbonCast). The run is published
    # about 4-5 h later, so set e.g. 6 for what an operational forecast issued at 00 UTC would have.
    weather_delay_hours: int
    # UTC hours at which training windows start (scoring uses utils.START_HOUR)
    # [0, 1, ..., 23] matches other baselines but causes higher cost of computation
    train_start_hours: tuple[int, ...]
    d_model: int                    # hidden size
    n_heads: int
    lstm_layers: int
    dropout: float
    learning_rate: float
    batch_size: int
    max_epochs: int
    patience: int                   # early stopping on the validation pinball loss
    grad_clip: float
    refit: bool                     # after early stopping, train again on training + validation
    seed: int

    @classmethod
    def load(cls, path=None) -> Config:
        return utils.config_from_dict(cls, utils.load_config("tft", path), "tft")

# Every region gets the same columns; a source a region does not have is 0. Columns of the
# emissions file not listed here (e.g. "unknown") are added to "other".
GENERATION_SOURCES: list[str] = ["coal", "nat_gas", "oil", "nuclear", "hydro", "solar", "wind", "geothermal", "biomass", "other"]
WEATHER_NAMES: list[str] = list(utils.WEATHER_COLUMNS)     # wind speed, temperature, dew point, solar radiation, precipitation
CALENDAR_NAMES: list[str] = ["hour sin", "hour cos", "weekday sin", "weekday cos", "day of year sin", "day of year cos"]
PAST_NAMES: list[str] = ["%CFE"] + [f"{s} share" for s in GENERATION_SOURCES] + CALENDAR_NAMES
FUTURE_NAMES: list[str] = [f"{n} forecast" for n in WEATHER_NAMES] + CALENDAR_NAMES + ["hours ahead", "7-day mean"]

# --- Data -------------------------------------------------------------------------------------
def load_generation(region: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Share (0-1) of each of GENERATION_SOURCES in total generation (utils.load_generation), for every
    hour of index; sources not in the list are added to "other"."""
    gen = utils.load_generation(region, index)
    extra = [c for c in gen.columns if c not in GENERATION_SOURCES]
    gen = gen.assign(other=gen.get("other", 0) + gen[extra].sum(axis=1)).reindex(columns=GENERATION_SOURCES, fill_value=0)
    return gen.div(gen.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

def calendar(index: pd.DatetimeIndex) -> NDArray[np.float64]:
    """(hour, 6): hour of day, day of week and day of year as sin and cos."""
    hour = 2 * np.pi * index.hour.to_numpy() / 24
    dow = 2 * np.pi * index.day_of_week.to_numpy() / 7
    doy = 2 * np.pi * index.day_of_year.to_numpy() / 365.25
    return np.column_stack([np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow), np.sin(doy), np.cos(doy)])

@dataclass
class WeatherStats:
    """Mean and standard deviation of each weather variable, used to standardize the model's input.
    Fitted on the region's runs before its validation period, and saved with the model."""
    mean: NDArray[np.float64]
    std: NDArray[np.float64]

def fit_weather_stats(w: WeatherRuns, cfe: pd.Series) -> WeatherStats:
    val_start, _, _ = utils.split_dates(cfe)
    fit = w.table[: max(1, int(hours_since_epoch(val_start)) // 24 - w.first_day)]
    return WeatherStats(fit.mean(axis=(0, 1)), fit.std(axis=(0, 1)) + 1e-6)

# --- All regions in one set of arrays ---------------------------------------------------------
# Every region's hourly series are stacked one after the other, each followed by HORIZON_HOURS empty
# hours so that a forecast can start right after the last hour of data. A window is the row of its
# forecast start in those arrays, and the region's position in `regions`; batch() builds the model
# inputs of a set of windows.
class Batch(TypedDict):
    region: IntArray        # (B,)
    past: FloatArray        # (B, HISTORY_HOURS, len(PAST_NAMES))
    future: FloatArray      # (B, HORIZON_HOURS, len(FUTURE_NAMES))
    base: FloatArray        # (B, HORIZON_HOURS): the 7-day mean (utils.mean_7d) / 100
    target: FloatArray      # (B, HORIZON_HOURS): (%CFE - 7-day mean) / 100

class Panel:
    def __init__(self, regions: list[str], series: dict[str, pd.Series], generation: dict[str, pd.DataFrame],
                 weather: dict[str, WeatherRuns], delay_hours: int,
                 weather_stats: dict[str, WeatherStats] | None = None, model_regions: list[str] | None = None) -> None:
        """weather_stats: the saved standardization of a trained model (default: fit it on the data).
        model_regions: the regions of the model, in its order (default: regions)."""
        self.regions: list[str] = regions
        self.series: dict[str, pd.Series] = series
        self.delay: int = delay_hours
        self.weather_stats: dict[str, WeatherStats] = {}
        model_regions = regions if model_regions is None else model_regions
        self.model_ids: IntArray = np.array([model_regions.index(r) for r in regions], dtype=np.int64)
        y, gen, cal, ts, wx = [], [], [], [], []
        row0, run0, first_day, n_runs = [], [], [], []
        rows = runs = 0
        for r in regions:
            cfe = series[r]
            stats = weather_stats[r] if weather_stats else fit_weather_stats(weather[r], cfe)
            self.weather_stats[r] = stats
            table = (weather[r].table - stats.mean) / stats.std
            hours = pd.date_range(cfe.index[0], periods=len(cfe) + HORIZON_HOURS, freq="h")   # data + the hours after it
            empty = np.full(HORIZON_HOURS, np.nan, dtype=np.float32)
            y.append(np.r_[cfe.to_numpy(np.float32) / 100, empty])
            gen.append(np.r_[generation[r].to_numpy(np.float32), np.zeros((HORIZON_HOURS, generation[r].shape[1]), np.float32)])
            cal.append(calendar(hours))
            ts.append(hours_since_epoch(hours))
            wx.append(table)
            row0.append(rows); run0.append(runs); first_day.append(weather[r].first_day); n_runs.append(len(table))
            rows += len(hours); runs += len(table)
        self.y: FloatArray = np.concatenate(y).astype(np.float32)            # %CFE / 100, every hour
        self.gen: FloatArray = np.concatenate(gen).astype(np.float32)        # source shares, every hour
        self.cal: FloatArray = np.concatenate(cal).astype(np.float32)        # calendar, every hour
        self.ts: IntArray = np.concatenate(ts)                               # hours since 1970-01-01
        self.wx: FloatArray = np.concatenate(wx).astype(np.float32)          # (run, hour ahead, variable), standardized
        self.row0: IntArray = np.array(row0)        # first row of each region
        self.run0: IntArray = np.array(run0)        # first run of each region
        self.first_day: IntArray = np.array(first_day)
        self.n_runs: IntArray = np.array(n_runs)

    def windows(self, region_id: int, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                start_hours: Sequence[int] = (utils.START_HOUR,)) -> IntArray:
        """(row, region) pairs of the windows utils.make_windows gives, with forecast starts at start_hours."""
        cfe = self.series[self.regions[region_id]]
        starts, _, _ = utils.make_windows(cfe, start, end, start_hour=None if len(start_hours) > 1 else start_hours[0])
        starts = starts[np.isin(starts.hour, start_hours)]
        rows = cfe.index.get_indexer(starts) + self.row0[region_id]
        return np.column_stack([rows, np.full(len(rows), region_id)]).astype(np.int64)

    def weather_forecast(self, region: IntArray, start: IntArray) -> FloatArray:
        """(window, hour ahead, variable): the latest run issued at least `delay` hours before each
        start. Runs outside the file are clipped to the first or last one; hours past a run's 167 h
        repeat its values 24 h (or 48, ...) earlier."""
        first = self.first_day[region]
        run_day = np.clip((start - self.delay) // 24, first, first + self.n_runs[region] - 1)
        ahead = (start - run_day * 24)[:, None] + np.arange(HORIZON_HOURS)
        over = ahead - (HORIZON_HOURS - 1)
        ahead = np.clip(np.where(over > 0, ahead - 24 * ((over + 23) // 24), ahead), 0, HORIZON_HOURS - 1)
        return self.wx[(self.run0[region] + run_day - first)[:, None], ahead]

    def batch(self, windows: IntArray) -> Batch:
        row, region = windows[:, 0], windows[:, 1]
        past_rows = row[:, None] + np.arange(-HISTORY_HOURS, 0)
        future_rows = row[:, None] + np.arange(HORIZON_HOURS)
        history = self.y[past_rows]
        base = utils.mean_7d(history).astype(np.float32)
        ahead = np.broadcast_to((np.arange(HORIZON_HOURS, dtype=np.float32) + 1) / HORIZON_HOURS, (len(row), HORIZON_HOURS))
        past = np.concatenate([history[..., None], self.gen[past_rows], self.cal[past_rows]], axis=-1)
        future = np.concatenate([self.weather_forecast(region, self.ts[row]), self.cal[future_rows], ahead[..., None],
                                 base[..., None]], axis=-1)
        return Batch(region=self.model_ids[region],
                     past=past.astype(np.float32),
                     future=future.astype(np.float32),
                     base=base,
                     target=self.y[future_rows] - base)

# --- The Temporal Fusion Transformer ----------------------------------------------------------
class GLU(nn.Module):
    """Gated linear unit: (W1 x) * sigmoid(W2 x)."""
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x: Tensor) -> Tensor:
        return F.glu(self.fc(self.drop(x)), dim=-1)

class GateAddNorm(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.glu = GLU(d_in, d_out, dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        return self.norm(self.glu(x) + skip)

class GRN(nn.Module):
    """Gated residual network, with an optional static context added before the non-linearity."""
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float, d_context: int | None = None) -> None:
        super().__init__()
        self.skip: nn.Module = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.context = nn.Linear(d_context, d_hidden, bias=False) if d_context else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.gate = GateAddNorm(d_hidden, d_out, dropout)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        h = self.fc1(x)
        if context is not None and self.context is not None:
            h = h + self.context(context if context.dim() == h.dim() else context.unsqueeze(1))   # (B, d) -> (B, 1, d) over time
        return self.gate(self.fc2(F.elu(h)), self.skip(x))

class VariableSelection(nn.Module):
    """Weights every input variable (softmax over variables) and sums their GRN-processed embeddings."""
    def __init__(self, n_vars: int, d_model: int, dropout: float, d_context: int | None = None) -> None:
        super().__init__()
        self.weights = GRN(n_vars * d_model, d_model, n_vars, dropout, d_context)
        self.per_var = nn.ModuleList(GRN(d_model, d_model, d_model, dropout) for _ in range(n_vars))

    def forward(self, x: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """x: (..., n_vars, d_model) -> (..., d_model), and the weights (..., n_vars)."""
        w = torch.softmax(self.weights(x.flatten(-2), context), dim=-1)
        processed = torch.stack([grn(x[..., i, :]) for i, grn in enumerate(self.per_var)], dim=-2)
        return (w.unsqueeze(-1) * processed).sum(dim=-2), w

class ContinuousEmbedding(nn.Module):
    """One linear embedding per continuous variable: (..., n_vars) -> (..., n_vars, d_model)."""
    def __init__(self, n_vars: int, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_vars, d_model) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_vars, d_model))

    def forward(self, x: Tensor) -> Tensor:
        return x.unsqueeze(-1) * self.weight + self.bias

class InterpretableAttention(nn.Module):
    """Multi-head attention whose heads share the value projection and are averaged, so the mean
    attention weights say which past and earlier future hours each forecast hour looks at."""
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.h, self.d_head = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, n_heads * self.d_head)
        self.k = nn.Linear(d_model, n_heads * self.d_head)
        self.v = nn.Linear(d_model, self.d_head)
        self.out = nn.Linear(self.d_head, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, query: Tensor, keys: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """query (B, Tq, d), keys (B, Tk, d), mask (Tq, Tk) True where not allowed
        -> (B, Tq, d), and the attention weights averaged over heads (B, Tq, Tk)."""
        b, tq, tk = query.shape[0], query.shape[1], keys.shape[1]
        q = self.q(query).view(b, tq, self.h, self.d_head).transpose(1, 2)
        k = self.k(keys).view(b, tk, self.h, self.d_head).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / self.d_head ** 0.5      # (B, heads, Tq, Tk)
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        heads = self.drop(attn) @ self.v(keys).unsqueeze(1)          # (B, heads, Tq, d_head)
        return self.out(heads.mean(dim=1)), attn.mean(dim=1)

class TFT(nn.Module):
    def __init__(self, n_regions: int, n_past: int, n_future: int, d_model: int, n_heads: int,
                 lstm_layers: int, dropout: float, n_quantiles: int = len(QUANTILES)) -> None:
        super().__init__()
        self.hyper: dict[str, int | float | bool] = dict(n_regions=n_regions, n_past=n_past, n_future=n_future, d_model=d_model,
                                                         n_heads=n_heads, lstm_layers=lstm_layers, dropout=dropout,
                                                         n_quantiles=n_quantiles)
        d = d_model
        self.lstm_layers = lstm_layers
        self.region = nn.Embedding(n_regions, d)
        self.static = GRN(d, d, d, dropout)
        self.ctx_select, self.ctx_enrich, self.ctx_h, self.ctx_c = (GRN(d, d, d, dropout) for _ in range(4))
        self.past_embed = ContinuousEmbedding(n_past, d)
        self.future_embed = ContinuousEmbedding(n_future, d)
        self.past_select = VariableSelection(n_past, d, dropout, d_context=d)
        self.future_select = VariableSelection(n_future, d, dropout, d_context=d)
        lstm_dropout = dropout if lstm_layers > 1 else 0.0
        self.encoder = nn.LSTM(d, d, lstm_layers, batch_first=True, dropout=lstm_dropout)
        self.decoder = nn.LSTM(d, d, lstm_layers, batch_first=True, dropout=lstm_dropout)
        self.post_lstm = GateAddNorm(d, d, dropout)
        self.enrich = GRN(d, d, d, dropout, d_context=d)
        self.attention = InterpretableAttention(d, n_heads, dropout)
        self.post_attention = GateAddNorm(d, d, dropout)
        self.position_wise = GRN(d, d, d, dropout)
        self.pre_output = GateAddNorm(d, d)
        self.output = nn.Linear(d, n_quantiles)

    def forward(self, region: Tensor, past: Tensor, future: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """region (B,), past (B, Tp, n_past), future (B, Tf, n_future)
        -> (B, Tf, quantiles), and the variable selection and attention weights."""
        t_past, t_future = past.shape[1], future.shape[1]
        s = self.static(self.region(region))                         # static context from the region
        c_select, c_enrich = self.ctx_select(s), self.ctx_enrich(s)
        h0 = self.ctx_h(s).unsqueeze(0).repeat(self.lstm_layers, 1, 1).contiguous()
        c0 = self.ctx_c(s).unsqueeze(0).repeat(self.lstm_layers, 1, 1).contiguous()
        x_past, w_past = self.past_select(self.past_embed(past), c_select)
        x_future, w_future = self.future_select(self.future_embed(future), c_select)
        out_past, state = self.encoder(x_past, (h0, c0))
        out_future, _ = self.decoder(x_future, state)
        temporal = self.post_lstm(torch.cat([out_past, out_future], dim=1), torch.cat([x_past, x_future], dim=1))
        enriched = self.enrich(temporal, c_enrich)
        query = enriched[:, t_past:]
        # forecast hour i (position t_past + i) sees the whole history and future hours up to itself
        mask = torch.ones(t_future, t_past + t_future, device=past.device).triu(t_past + 1).bool()
        attended, attn = self.attention(query, enriched, mask)
        x = self.position_wise(self.post_attention(attended, query))
        x = self.pre_output(x, temporal[:, t_past:])
        return self.output(x), dict(past=w_past, future=w_future, attention=attn)

def pinball(pred: Tensor, target: Tensor, quantiles: Tensor) -> Tensor:
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean()

# --- Training and prediction ------------------------------------------------------------------
def to_device(batch: Batch, device: torch.device) -> dict[str, Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in batch.items()}

def run_model(model: TFT, b: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
    """Quantile forecasts of the change from the 7-day mean, in %CFE / 100, (B, 168, quantiles)."""
    return model(b["region"], b["past"], b["future"])

@torch.no_grad()
def predict(model: TFT, panel: Panel, windows: IntArray, device: torch.device,
            batch_size: int = 256) -> tuple[NDArray[np.float32], dict[str, NDArray[np.floating]]]:
    """Quantile forecasts in pp (n, 168, quantiles), sorted and clipped to 0-100, and the mean
    variable selection weights {past, future} and attention (168, 336) over the windows."""
    model.eval()
    preds: list[NDArray[np.float32]] = []
    sums: dict[str, NDArray[np.floating]] = {}
    for i in range(0, len(windows), batch_size):
        b = to_device(panel.batch(windows[i:i + batch_size]), device)
        pred, weights = run_model(model, b)
        preds.append((pred + b["base"].unsqueeze(-1)).float().cpu().numpy())    # 7-day mean + change
        for k, w in weights.items():
            total = w.sum(dim=0) if k == "attention" else w.sum(dim=(0, 1)) / w.shape[1]
            sums[k] = sums.get(k, 0) + total.float().cpu().numpy()
    quantiles = np.sort(np.clip(np.concatenate(preds) * 100, 0, 100), axis=-1)
    return quantiles, {k: v / max(len(windows), 1) for k, v in sums.items()}

def val_loss(model: TFT, panel: Panel, windows: IntArray, device: torch.device) -> tuple[float, float]:
    """Mean pinball loss and MAE of the median, both in pp."""
    q, _ = predict(model, panel, windows, device)
    actual = panel.y[windows[:, 0, None] + np.arange(HORIZON_HOURS)] * 100
    diff = actual[..., None] - q
    alpha = np.array(QUANTILES)
    return float(np.maximum(alpha * diff, (alpha - 1) * diff).mean()), float(np.abs(diff[..., MEDIAN]).mean())

def train(panel: Panel, train_windows: IntArray, device: torch.device, cfg: Config, val_windows: IntArray | None = None,
          epochs: int | None = None, label: str = "") -> tuple[TFT, int]:
    """Without val_windows: train for exactly `epochs` epochs. With them: stop when the validation
    pinball loss has not improved for cfg.patience epochs (at most cfg.max_epochs) and return the best
    model and its epoch."""
    epochs = cfg.max_epochs if epochs is None else epochs
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = TFT(len(panel.regions), len(PAST_NAMES), len(FUTURE_NAMES), cfg.d_model, cfg.n_heads, cfg.lstm_layers, cfg.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    q = torch.tensor(QUANTILES, device=device)
    best, best_epoch = np.inf, 0
    best_state: dict[str, Tensor] | None = None
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(train_windows))
        total = 0.0
        for i in range(0, len(order), cfg.batch_size):
            b = to_device(panel.batch(train_windows[order[i:i + cfg.batch_size]]), device)
            pred, _ = run_model(model, b)
            loss = pinball(pred, b["target"], q)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item() * len(b["region"])
        line = f"  {label}epoch {epoch:3d}: train pinball {total / len(order) * 100:.3f} pp"
        if val_windows is not None:
            v_pinball, v_mae = val_loss(model, panel, val_windows, device)
            line += f", validation pinball {v_pinball:.3f} pp, MAE {v_mae:.3f} pp"
            if v_pinball < best:
                best, best_epoch = v_pinball, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                line += " *"
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
        if val_windows is not None and epoch - best_epoch >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (max(best_epoch, 1) if val_windows is not None else epochs)

# --- Trained model: train, save, load ---------------------------------------------------------
# Use from Python (main.py runs these from the command line):
#     import cfe_7day_tft as tft
#     m = tft.train_model(tft.Config.load(), ["DE", "PL"])    # or tft.load_model("results/cfe_7day_tft/tft_model.pt")
#     tft.save_model(m, "my_model.pt")
#     test, importance = tft.test_forecasts(m)                # the test-period forecasts of each region
#     fc = tft.forecast(m, "DE")                              # the 168 h after the last hour of data
#     fc = tft.forecast(m, "DE", "2026-03-01")                # or from any hour with 168 h of data before it

SAVE_FORMAT = "cfe_7day_tft/4"                  # older files (/1: no 7-day mean input; /2: no saved settings; /3: direct %CFE) are refused

@dataclass
class TrainedTFT:
    model: TFT
    cfg: Config                                     # the settings it was trained with
    regions: list[str]                              # in the order of the model's region embedding
    weather_stats: dict[str, WeatherStats]          # standardization of each region's weather
    data_period: dict[str, tuple[pd.Timestamp, pd.Timestamp]]   # first and last hour of %CFE data each region was split on
    epochs: int

    @property
    def weather_delay(self) -> int:
        return self.cfg.weather_delay_hours

def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data(regions: Sequence[str] | None = None, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None,
              ) -> tuple[list[str], dict[str, pd.Series], dict[str, pd.DataFrame], dict[str, WeatherRuns]]:
    """%CFE, generation shares and weather of every region with enough data for training and scoring."""
    names: list[str] = []
    series: dict[str, pd.Series] = {}
    generation: dict[str, pd.DataFrame] = {}
    weather: dict[str, WeatherRuns] = {}
    for region in utils.find_regions(list(regions) if regions else None, weather=True):
        try:
            cfe = utils.load_region(region, None if start is None else str(start), None if end is None else str(end))
        except SystemExit as e:
            print(f"skipping {e}")
            continue
        w = utils.load_weather_runs(region)
        if w is None:
            print(f"skipping {region}: no weather data (run `python src/data_collection.py weather`).")
            continue
        _, test_start, test_end = utils.split_dates(cfe)
        last_start = test_end - pd.Timedelta(hours=HORIZON_HOURS)
        if w.first_day * 24 > hours_since_epoch(test_start) or (w.first_day + len(w.table)) * 24 <= hours_since_epoch(last_start):
            print(f"skipping {region}: the weather runs do not cover its test period.")
            continue
        names.append(region)
        series[region], generation[region], weather[region] = cfe, load_generation(region, cfe.index), w
    if not names:
        raise SystemExit("No region has enough generation and weather data.")
    return names, series, generation, weather

def train_model(cfg: Config, regions: Sequence[str] | None = None, start: str | None = None, end: str | None = None,
                device: str = "auto") -> TrainedTFT:
    """Train a TFT on every region given (default: all with enough data), with early stopping on each
    region's validation period and then, if cfg.refit, a refit on training + validation."""
    dev = pick_device(device)
    names, series, generation, weather = load_data(regions, start, end)
    panel = Panel(names, series, generation, weather, cfg.weather_delay_hours)
    early, full, val = [], [], []
    for i, r in enumerate(names):
        val_start, test_start, _ = utils.split_dates(series[r])
        early.append(panel.windows(i, series[r].index[0], val_start, cfg.train_start_hours))    # targets before validation
        full.append(panel.windows(i, series[r].index[0], test_start, cfg.train_start_hours))    # targets before test
        val.append(panel.windows(i, val_start, test_start))
    early_w, full_w, val_w = np.concatenate(early), np.concatenate(full), np.concatenate(val)
    print(f"{len(names)} regions ({', '.join(names)}); windows: {len(early_w)} training, {len(val_w)} validation; "
          f"device {dev}; weather delay {cfg.weather_delay_hours} h")
    t0 = time.time()
    print("Training with early stopping on the validation period")
    model, best_epoch = train(panel, early_w, dev, cfg, val_windows=val_w)
    if cfg.refit:
        print(f"Refitting on training + validation for {best_epoch} epochs")
        model, _ = train(panel, full_w, dev, cfg, epochs=best_epoch, label="refit ")
    print(f"trained in {(time.time() - t0) / 60:.1f} min")
    return TrainedTFT(model, cfg, names, panel.weather_stats, {r: (series[r].index[0], series[r].index[-1]) for r in names}, best_epoch)

def save_model(m: TrainedTFT, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format=SAVE_FORMAT, state=m.model.state_dict(), hyper=m.model.hyper, regions=m.regions,
                    past=PAST_NAMES, future=FUTURE_NAMES, quantiles=QUANTILES,
                    weather_stats={r: (s.mean.tolist(), s.std.tolist()) for r, s in m.weather_stats.items()},
                    data_period={r: (str(a), str(b)) for r, (a, b) in m.data_period.items()},
                    config=asdict(m.cfg), epochs=m.epochs), path)
    print("saved model", utils.shown_path(path))
    return path

def load_model(path: str | Path, device: str = "auto") -> TrainedTFT:
    """A model saved by save_model, with the settings it was trained with (not those of configs/tft.json)."""
    dev = pick_device(device)
    ckpt = torch.load(Path(path), map_location=dev)
    if ckpt.get("format") != SAVE_FORMAT:
        raise SystemExit(f"{utils.shown_path(Path(path))} is not a model saved by this version of cfe_7day_tft.py; train a new one.")
    if ckpt["past"] != PAST_NAMES or ckpt["future"] != FUTURE_NAMES or ckpt["quantiles"] != QUANTILES:
        raise SystemExit(f"{utils.shown_path(Path(path))} was trained with other inputs or quantiles than this code uses; train a new one.")
    model = TFT(**ckpt["hyper"]).to(dev)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return TrainedTFT(model, utils.config_from_dict(Config, ckpt["config"], "saved tft model"), ckpt["regions"],
                      {r: WeatherStats(np.array(a), np.array(b)) for r, (a, b) in ckpt["weather_stats"].items()},
                      {r: (pd.Timestamp(a), pd.Timestamp(b)) for r, (a, b) in ckpt["data_period"].items()}, ckpt["epochs"])

def model_device(m: TrainedTFT) -> torch.device:
    return next(m.model.parameters()).device

# --- Using a trained model: scores and forecasts ----------------------------------------------
class TestForecasts(TypedDict):
    starts: pd.DatetimeIndex        # utils.make_windows of the test period
    history: np.ndarray
    actual: np.ndarray
    quantiles: np.ndarray           # (forecast, hour ahead, quantile), %CFE

def test_forecasts(m: TrainedTFT, regions: Sequence[str] | None = None) -> tuple[dict[str, TestForecasts], pd.DataFrame]:
    """The model's forecasts of the test period of each region (default: all it was trained on), on the
    same data period as in training so that the test period is the one held out; and the mean variable
    selection weight of each input over those forecasts."""
    names = list(regions) if regions else m.regions
    unknown = [r for r in names if r not in m.regions]
    if unknown:
        raise SystemExit(f"The model was not trained on {', '.join(unknown)}; it knows {', '.join(m.regions)}.")
    dev = model_device(m)
    series: dict[str, pd.Series] = {}
    generation: dict[str, pd.DataFrame] = {}
    weather: dict[str, WeatherRuns] = {}
    for r in names:
        first, last = m.data_period[r]
        _, cfe, gen, w = load_data([r], first, last)
        series[r], generation[r], weather[r] = cfe[r], gen[r], w[r]
        if series[r].index[0] != first or series[r].index[-1] != last:
            raise SystemExit(f"{r}: the data files no longer cover {first} to {last}, the period the model was trained on.")
    panel = Panel(names, series, generation, weather, m.weather_delay, m.weather_stats, m.regions)
    out: dict[str, TestForecasts] = {}
    weight_sums: list[tuple[dict[str, NDArray[np.floating]], int]] = []
    for i, region in enumerate(names):
        starts, history, actual = utils.make_windows(series[region])
        quantiles, weights = predict(m.model, panel, panel.windows(i), dev)
        weight_sums.append((weights, len(starts)))
        out[region] = TestForecasts(starts=starts, history=history, actual=actual, quantiles=quantiles)
    n = sum(k for _, k in weight_sums)
    mean_w = {k: sum(w[k] * c for w, c in weight_sums) / n for k in ("past", "future")}
    importance = pd.concat({"past 168 h": pd.Series(mean_w["past"], PAST_NAMES),
                            "next 168 h": pd.Series(mean_w["future"], FUTURE_NAMES)},
                           names=["inputs", "variable"]).rename("weight").to_frame()
    return out, importance

def forecast(m: TrainedTFT, region: str, start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The 168 h forecast of `region` from `start` (default: the hour after the last hour of data),
    with all the data in the data folder. start needs 168 h of %CFE data before it, and a GFS run
    issued by start - weather_delay. One row per hour: the quantiles (the median is the forecast)
    and, where the data already has it, the actual %CFE."""
    if region not in m.regions:
        raise SystemExit(f"The model was not trained on {region}; it knows {', '.join(m.regions)}.")
    cfe = utils.load_cfe(region)
    w = utils.load_weather_runs(region)
    if w is None:
        raise SystemExit(f"{region}: no weather data (run `python src/data_collection.py weather`).")
    t0 = cfe.index[-1] + pd.Timedelta(hours=1) if start is None else pd.Timestamp(start)
    if t0 != t0.floor("h"):
        raise SystemExit(f"The forecast start must be a whole hour, not {t0}.")
    if t0 - pd.Timedelta(hours=HISTORY_HOURS) < cfe.index[0] or t0 > cfe.index[-1] + pd.Timedelta(hours=1):
        raise SystemExit(f"{region}: a forecast from {t0} needs %CFE data from {t0 - pd.Timedelta(hours=HISTORY_HOURS)} to "
                         f"{t0 - pd.Timedelta(hours=1)}; the data covers {cfe.index[0]} to {cfe.index[-1]}.")
    run_day = (int(hours_since_epoch(t0)) - m.weather_delay) // 24
    if not w.first_day <= run_day < w.first_day + len(w.table):
        raise SystemExit(f"{region}: a forecast from {t0} needs the GFS run of {pd.Timestamp(run_day * 24, unit='h'):%Y-%m-%d}, "
                         "which is not in the weather file (run `python src/data_collection.py weather`).")
    history = cfe.loc[: t0 - pd.Timedelta(hours=1)]
    panel = Panel([region], {region: history}, {region: load_generation(region, history.index)}, {region: w},
                  m.weather_delay, m.weather_stats, m.regions)
    quantiles, _ = predict(m.model, panel, np.array([[len(history), 0]], dtype=np.int64), model_device(m))
    times = pd.date_range(t0, periods=HORIZON_HOURS, freq="h")
    table = pd.DataFrame({f"q{alpha:g}": quantiles[0, :, j] for j, alpha in enumerate(QUANTILES)}, index=times)
    table.insert(0, "hours ahead", np.arange(1, HORIZON_HOURS + 1))
    table.insert(1, "forecast", table.pop(f"q{QUANTILES[MEDIAN]:g}"))
    table["actual"] = cfe.reindex(times).to_numpy()
    return table.rename_axis("target time")
