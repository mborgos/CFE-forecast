"""7-day %CFE forecasts with a small Temporal Fusion Transformer (https://arxiv.org/abs/1912.09363), one per region.

    python src/main.py tft                   TFT and TFT quantile, without and with the weather
    python src/main.py tft --no-weather      both from the history of %CFE only

They are the same network trained with the pinball loss: TFT on the median alone, TFT quantile on all QUANTILES at once.
The hyperparameters are in configs/tft.json. Its relative_inputs chooses how the network sees the history:
    false   %CFE itself and the day of year
    true    %CFE minus the mean of the 7 days of history, without the day of year. The network then cannot learn the usual
            level of a season, which misleads it when a region's %CFE moves to a new level (CISO in 2026).
Either way it predicts the difference to the 7-day mean.
"""
from typing import cast
import numpy as np
import pandas as pd
import torch
from torch import nn
import utils
from models.naive import mean_7d
from utils import (HISTORY_HOURS, HORIZON_HOURS, QUANTILES, TFT, TFT_Q, TFT_Q_WX, TFT_WX, WEATHER, Prediction, RegionInputs, Weather,
                   load_config)

CONFIG = load_config("tft")
MODEL_QUANTILES = {TFT: [0.5], TFT_WX: [0.5], TFT_Q: QUANTILES, TFT_Q_WX: QUANTILES}
RELATIVE_INPUTS: bool = CONFIG["relative_inputs"]
LEVEL_SCALE = 20                    # %CFE differences to the mean of the history are divided by this
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# --- Network ------------------------------------------------------------------------------------
# Simpler than the paper in two ways: there are no static inputs, because each region has its own model, and the
# attention is PyTorch's standard multi-head attention.

class AddGated(nn.Module):
    """norm(x + gate(y)): the gate lets the network skip y."""
    def __init__(self, size: int, dropout: float):
        super().__init__()
        self.gate = nn.Sequential(nn.Dropout(dropout), nn.Linear(size, 2 * size), nn.GLU(dim=-1))
        self.norm = nn.LayerNorm(size)

    def forward(self, x, y):
        return self.norm(x + self.gate(y))

class GRN(nn.Module):
    """Gated residual network: two dense layers that can be skipped."""
    def __init__(self, n_in: int, size: int, n_out: int, dropout: float):
        super().__init__()
        self.skip = nn.Linear(n_in, n_out) if n_in != n_out else nn.Identity()
        self.dense = nn.Sequential(nn.Linear(n_in, size), nn.ELU(), nn.Linear(size, n_out))
        self.add = AddGated(n_out, dropout)

    def forward(self, x):
        return self.add(self.skip(x), self.dense(x))

class VariableSelection(nn.Module):
    """(batch, hour, variable) -> (batch, hour, size): embeds each variable and averages them with learned weights."""
    def __init__(self, n_variables: int, size: int, dropout: float):
        super().__init__()
        self.embed = nn.ModuleList([nn.Linear(1, size) for _ in range(n_variables)])
        self.process = nn.ModuleList([GRN(size, size, size, dropout) for _ in range(n_variables)])
        self.weigh = GRN(n_variables * size, size, n_variables, dropout)

    def forward(self, x):
        embedded = [embed(x[..., i:i + 1]) for i, embed in enumerate(self.embed)]
        weights = torch.softmax(self.weigh(torch.cat(embedded, dim=-1)), dim=-1)
        values = torch.stack([process(e) for process, e in zip(self.process, embedded)], dim=-1)
        return (values * weights.unsqueeze(-2)).sum(dim=-1)

class TemporalFusionTransformer(nn.Module):
    """(batch, HISTORY_HOURS, past variable), (batch, HORIZON_HOURS, future variable) -> (batch, HORIZON_HOURS, quantile)"""
    def __init__(self, n_past: int, n_future: int, n_quantiles: int, size: int, heads: int, dropout: float):
        super().__init__()
        self.select_past = VariableSelection(n_past, size, dropout)
        self.select_future = VariableSelection(n_future, size, dropout)
        self.encoder = nn.LSTM(size, size, batch_first=True)
        self.decoder = nn.LSTM(size, size, batch_first=True)
        self.add_lstm = AddGated(size, dropout)
        self.enrich = GRN(size, size, size, dropout)
        self.attention = nn.MultiheadAttention(size, heads, dropout=dropout, batch_first=True)
        self.add_attention = AddGated(size, dropout)
        self.feed_forward = GRN(size, size, size, dropout)
        self.add_output = AddGated(size, dropout)
        self.output = nn.Linear(size, n_quantiles)
        # each hour ahead attends to the history and to the hours ahead up to itself (True: hidden)
        hidden = torch.ones(HORIZON_HOURS, HISTORY_HOURS + HORIZON_HOURS, dtype=torch.bool).triu(HISTORY_HOURS + 1)
        self.register_buffer("hidden", hidden)

    def forward(self, past, future):
        past, future = self.select_past(past), self.select_future(future)
        encoded, state = self.encoder(past)
        decoded, _ = self.decoder(future, state)
        temporal = self.add_lstm(torch.cat([past, future], dim=1), torch.cat([encoded, decoded], dim=1))
        enriched = self.enrich(temporal)
        ahead = enriched[:, HISTORY_HOURS:]
        attended, _ = self.attention(ahead, enriched, enriched, attn_mask=self.hidden, need_weights=False)
        x = self.feed_forward(self.add_attention(ahead, attended))
        return self.output(self.add_output(temporal[:, HISTORY_HOURS:], x))


# --- Inputs -------------------------------------------------------------------------------------
# past:   %CFE and the calendar, for each hour of history
# future: the 7-day mean forecast and the calendar, for each hour ahead
# target: the difference to the 7-day mean, as for XGBoost
# %CFE is scaled from 0-100 to 0-1, and the differences by SCALE.
# With the weather, both also have the five GFS variables and whether they are missing (1 or 0). As for the other models,
# the past ones are from each day's own run at leads 0-23, the future ones from the 00 UTC run of the start day.

SCALE = 10.0        # pp

def calendar(starts: pd.DatetimeIndex, hours: np.ndarray) -> np.ndarray:
    """(forecast, hour, 6): sin and cos of the hour of day, day of week and day of year, `hours` after each start."""
    times = pd.DatetimeIndex((starts.values[:, None] + hours.astype("timedelta64[h]")).ravel())
    cycles = np.column_stack([times.hour / 24, times.day_of_week / 7, times.day_of_year / 365.25]) * 2 * np.pi
    return np.hstack([np.sin(cycles), np.cos(cycles)]).reshape(len(starts), len(hours), 6)

def scale_weather(weather: Weather, test_start: pd.Timestamp) -> Weather:
    """The weather with each variable at mean 0 and standard deviation 1 over the runs before the test period."""
    before_test = weather.runs[:(test_start - weather.first_run).days]
    mean, std = np.nanmean(before_test, axis=(0, 1)), np.nanstd(before_test, axis=(0, 1))
    return weather._replace(runs=(weather.runs - mean) / (std + 1e-6))

def fill_missing(values: np.ndarray) -> np.ndarray:
    """(forecast, hour, variable) scaled weather, with 0, the mean, where it is missing and one more variable that says so."""
    missing = np.isnan(values).any(axis=-1, keepdims=True)
    return np.concatenate([np.nan_to_num(values), missing], axis=-1)

def make_inputs(starts: pd.DatetimeIndex, history: np.ndarray, weather: Weather | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """weather: from scale_weather, or None for the models without it."""
    past_cfe, future_cfe = history / 100, mean_7d(history) / 100
    past_calendar, future_calendar = calendar(starts, np.arange(-HISTORY_HOURS, 0)), calendar(starts, np.arange(HORIZON_HOURS))
    if RELATIVE_INPUTS:
        level = history.mean(axis=1, keepdims=True)
        past_cfe, future_cfe = (history - level) / LEVEL_SCALE, (mean_7d(history) - level) / LEVEL_SCALE
        without_day_of_year = [0, 1, 3, 4]                  # sin and cos of the hour of day and day of week
        past_calendar, future_calendar = past_calendar[..., without_day_of_year], future_calendar[..., without_day_of_year]
    past = [past_cfe[..., None], past_calendar]
    future = [future_cfe[..., None], future_calendar]
    if weather is not None:
        past.append(fill_missing(utils.past_weather(weather, starts, HISTORY_HOURS)))
        future.append(fill_missing(utils.forecast_weather(weather, starts)))
    return to_tensor(np.concatenate(past, axis=-1)), to_tensor(np.concatenate(future, axis=-1))

def to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=DEVICE)


# --- Training -----------------------------------------------------------------------------------
# As for XGBoost and LightGBM: the number of epochs is chosen by early stopping on the validation period, then the
# model is trained again on everything before the test period for that many epochs.

def pinball_loss(prediction: torch.Tensor, target: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    """prediction: (batch, hour ahead, quantile), target: (batch, hour ahead)."""
    error = target.unsqueeze(-1) - prediction
    q = torch.tensor(quantiles, dtype=torch.float32, device=error.device)
    return torch.maximum(q * error, (q - 1) * error).mean()

def run_model(model: nn.Module, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
    """The model's output for every forecast, in batches."""
    model.eval()
    size = CONFIG["batch_size"]
    with torch.no_grad():
        return torch.cat([model(past[i:i + size], future[i:i + size]) for i in range(0, len(past), size)])

def train(data: tuple[torch.Tensor, ...], quantiles: list[float], epochs: int, label: str,
          val: tuple[torch.Tensor, ...] | None = None) -> tuple[nn.Module, int]:
    """data and val: (past, future, target). Returns the model after the last epoch and the best epoch: the one with
    the lowest loss on val, or the last one without val. With val, stops after `patience` epochs without improvement."""
    torch.manual_seed(0)
    past, future, target = data
    model = TemporalFusionTransformer(past.shape[-1], future.shape[-1], len(quantiles), CONFIG["hidden_size"], CONFIG["heads"],
                                      CONFIG["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    best_loss, best_epoch = float("inf"), epochs
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(past), device=DEVICE).split(CONFIG["batch_size"]):
            optimizer.zero_grad()
            pinball_loss(model(past[rows], future[rows]), target[rows], quantiles).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        progress = f"    {label}: epoch {epoch}/{epochs}"
        if val is not None:
            loss = pinball_loss(run_model(model, val[0], val[1]), val[2], quantiles).item()
            progress += f", validation loss {loss * SCALE:.3f} pp"
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
        print(progress, flush=True)
        if val is not None and epoch - best_epoch >= CONFIG["patience"]:
            break
    return model, best_epoch

def fit_tft(cfe: pd.Series, quantiles: list[float], label: str = TFT, weather: Weather | None = None) -> tuple[nn.Module, int]:
    """The model trained on everything before the test period, and its number of epochs."""
    val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    keep = np.isfinite(history).all(axis=1) & np.isfinite(actual).all(axis=1) & (starts.hour % CONFIG["window_step_hours"] == 0)
    starts, history, actual = starts[keep], history[keep], actual[keep]
    data = (*make_inputs(starts, history, weather), to_tensor((actual - mean_7d(history)) / SCALE))
    is_train = torch.tensor(np.asarray(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start), device=DEVICE)
    is_val = torch.tensor(np.asarray(starts >= val_start), device=DEVICE)
    _, epochs = train(tuple(x[is_train] for x in data), quantiles, CONFIG["max_epochs"], f"{label}, early stopping",
                      val=tuple(x[is_val] for x in data))
    return train(data, quantiles, epochs, f"{label}, final fit")

def tft_forecast(model: nn.Module, starts: pd.DatetimeIndex, history: np.ndarray, weather: Weather | None = None) -> np.ndarray:
    """(forecast, hour ahead, quantile) array. Sorting each row keeps the quantiles from crossing."""
    difference = run_model(model, *make_inputs(starts, history, weather)).cpu().numpy() * SCALE
    return np.sort(np.clip(mean_7d(history)[..., None] + difference, 0, 100), axis=-1)


# --- Forecasts of one region --------------------------------------------------------------------
def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    """Fit the chosen models, TFT, TFT_Q, TFT_WX or TFT_Q_WX, on the region and forecast its test windows."""
    scaled_weather = None
    if inputs.weather is not None:
        _, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, inputs.cfe.index))
        scaled_weather = scale_weather(inputs.weather, test_start)
    forecasts, quantiles, epochs = {}, {}, []
    for name in models:
        levels, weather = MODEL_QUANTILES[name], scaled_weather if name.endswith(WEATHER) else None
        model, n_epochs = fit_tft(inputs.cfe, levels, name, weather)
        q = tft_forecast(model, inputs.starts, inputs.history, weather)
        forecasts[name] = q[..., levels.index(0.5)]
        if len(levels) > 1:
            quantiles[name] = q
        epochs.append(f"{name} epochs {n_epochs}")
    inputs_note = "relative inputs" if RELATIVE_INPUTS else "absolute inputs"
    return Prediction(forecasts, quantiles, note=f"{', '.join(epochs)} ({inputs_note})")
