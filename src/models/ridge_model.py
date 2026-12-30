"""7-day %CFE forecasts with ridge regression, with or without GFS weather.

    python src/main.py ridge                   ridge regression with the weather
    python src/main.py ridge --no-weather      on lags only

Ridge regression is linear least squares with an L2 penalty on the weights. It is fitted from the Gram matrix of the
features (X'X), built in batches, so that every candidate penalty is a small linear solve and memory stays low.
The hyperparameters are in configs/ridge.json.
"""
import numpy as np
import pandas as pd
import utils
from models.naive import mean_7d
from models.tree_features import LAG_FEATURE_NAMES, FeatureFn, features_for
from utils import HORIZON_DAYS, HORIZON_HOURS, Prediction, RegionInputs, load_config

CONFIG = load_config("ridge")

# - What it predicts: the correction to the 7-day mean, as XGBoost. The forecast is the 7-day mean plus that correction,
#   clipped to 0-100.
# - Loss: mean squared error + alpha |w|^2 on the standardised features; the intercept is not penalised.
# - Features: the 46 lag features of tree_features.py (and its 11 weather features), with hour of day, day of week and
#   the forecast day one-hot encoded, as a linear model cannot use them as numbers. With "relative_inputs", the features
#   that are levels of %CFE (the daily means, the same hour on the last 7 days and their mean) are taken relative to the
#   mean of the window's history, and the day of year is left out, as in TFT. Every column is standardised on the rows
#   the model is fitted on; missing weather becomes 0, its mean.
# - Training: on forecasts starting every window_step_hours hours of the day, before the test period. Each alpha in
#   alpha_grid is fitted on the windows whose targets end before the validation period, and the one with the lowest MAE
#   on the validation windows is refitted on everything before the test period.

HOUR_OF_DAY, DAY_OF_WEEK, HOURS_AHEAD = (LAG_FEATURE_NAMES.index(name) for name in ("hour of day", "day_of_week", "how_far_in_future"))
DAY_OF_YEAR = [LAG_FEATURE_NAMES.index(name) for name in ("sin(time)", "cos(time)")]
DAY_MEANS = [i for i, name in enumerate(LAG_FEATURE_NAMES) if name.startswith("day_mean_lag")]
LEVELS = DAY_MEANS + [i for i, name in enumerate(LAG_FEATURE_NAMES) if name.startswith(("same_hour_lag", "last_week_mean"))]
RELATIVE = CONFIG["relative_inputs"]
BATCH = 100_000                                 # rows per batch of X'X


# --- Features ---------------------------------------------------------------------------------
def one_hot(values: np.ndarray, n: int) -> np.ndarray:
    return (values.astype(int)[:, None] == np.arange(n)).astype(np.float32)

def design(X: np.ndarray) -> np.ndarray:
    """The features of tree_features.py with hour of day, day of week and the forecast day one-hot encoded, and with
    relative_inputs the levels relative to the window's mean (the mean of its 7 daily means) and no day of year."""
    day = (X[:, HOURS_AHEAD] - 1) // 24
    if RELATIVE:
        X = X.copy()
        X[:, LEVELS] -= X[:, DAY_MEANS].mean(axis=1, keepdims=True)
    numeric = np.delete(X, [HOUR_OF_DAY, DAY_OF_WEEK] + (DAY_OF_YEAR if RELATIVE else []), axis=1)
    return np.hstack([numeric, one_hot(X[:, HOUR_OF_DAY], 24), one_hot(X[:, DAY_OF_WEEK], 7), one_hot(day, HORIZON_DAYS)])


# --- The model --------------------------------------------------------------------------------
class Ridge:
    """Standardised features -> linear model of the correction to the 7-day mean (pp)."""
    def __init__(self, mean: np.ndarray, std: np.ndarray, coef: np.ndarray, intercept: float):
        self.mean, self.std, self.coef, self.intercept = mean, std, coef, intercept

    def correction(self, raw: np.ndarray) -> np.ndarray:
        """The correction to the 7-day mean (pp) for rows of design()."""
        return np.nan_to_num((raw - self.mean) / self.std) @ self.coef + self.intercept

class Gram:
    """X'X, X'y and the column means and spreads of the rows the model is fitted on, so that a ridge regression for
    any alpha is one solve."""
    def __init__(self, raw: np.ndarray, y: np.ndarray):
        self.n = len(y)
        self.mean = np.nan_to_num(np.nanmean(raw, axis=0))
        self.std = np.nanstd(raw, axis=0)
        self.std[~(self.std > 1e-6)] = 1.0                      # constant or all-missing columns
        self.y_mean = float(y.mean())
        k = raw.shape[1]
        self.xtx, self.xty = np.zeros((k, k)), np.zeros(k)
        for i in range(0, self.n, BATCH):
            Z = np.nan_to_num((raw[i:i + BATCH] - self.mean) / self.std).astype(np.float64)
            self.xtx += Z.T @ Z
            self.xty += Z.T @ (y[i:i + BATCH] - self.y_mean)

    def fit(self, alpha: float) -> Ridge:
        coef = np.linalg.solve(self.xtx / self.n + alpha * np.eye(len(self.xty)), self.xty / self.n)
        return Ridge(self.mean, self.std, coef, self.y_mean)

def fit(cfe: pd.Series, features: FeatureFn) -> tuple[Ridge, float]:
    """The model and the alpha picked on the validation period."""
    val_start, test_start, _ = utils.split_dates(pd.DatetimeIndex(cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    keep = starts.hour % CONFIG["window_step_hours"] == 0
    starts, history, actual = starts[keep], history[keep], actual[keep]
    raw = design(features(starts, history))
    y = (actual - mean_7d(history)).ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)

    gram = Gram(raw[train], y[train])
    maes = {alpha: np.abs(gram.fit(alpha).correction(raw[val]) - y[val]).mean() for alpha in CONFIG["alpha_grid"]}
    best = min(maes, key=maes.__getitem__)
    return Gram(raw, y).fit(best), best

def forecast(model: Ridge, starts: pd.DatetimeIndex, history: np.ndarray, features: FeatureFn) -> np.ndarray:
    correction = model.correction(design(features(starts, history))).reshape(len(starts), HORIZON_HOURS)
    return np.clip(mean_7d(history) + correction, 0, 100)

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    """Fit the chosen models, RIDGE or RIDGE_WX, on the region and forecast its test windows."""
    forecasts, notes = {}, []
    for name in models:
        features = features_for(name, inputs)
        model, alpha = fit(inputs.cfe, features)
        forecasts[name] = forecast(model, inputs.starts, inputs.history, features)
        notes.append(f"{name} alpha {alpha:g}")
    return Prediction(forecasts, note=", ".join(notes) + (" (relative inputs)" if RELATIVE else ""))
