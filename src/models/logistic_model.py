"""7-day %CFE forecasts with logistic regression.
%CFE / 100 is treated as the probability that an hour's electricity is carbon-free.
The hyperparameters are in configs/logistic.json.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit
import utils
from models.naive import mean_7d
from models.tree_features import LAG_FEATURE_NAMES, WEATHER_FEATURE_NAMES, FeatureFn, features_for
from utils import HORIZON_DAYS, HORIZON_HOURS, LOGIT_WX, Prediction, RegionInputs, load_config

CONFIG = load_config("logistic")

# - What it predicts: p = sigmoid(offset + b + w . x), the share of carbon-free energy, and the forecast
#   is 100 p. With "anchor_to_mean_7d" the offset is logit(7-day mean), so that the model learns the
#   correction to the 7-day mean in log-odds and, with nothing to learn, falls back to it.
#   Without it the offset is 0 and the model predicts %CFE from the features alone.
# - Features: the 46 lag features of tree_features.py (and its 11 weather features), with hour of day,
#   day of week and the forecast day one-hot encoded, as a linear model cannot use them as numbers.
#   With "relative_inputs" (only with the offset), the features that are levels of %CFE (the daily
#   means, the same hour on the last 7 days and their mean) are taken relative to the mean of the
#   window's history, and the day of year is left out.
# - Loss: binomial log-loss with the share as the target, plus l2 * |w|^2 / 2 (not on the intercept).
# - Training: on forecasts starting every window_step_hours hours of the day, before the test period.
#   Each strength in l2_grid is fitted on the windows whose targets end before the validation period,
#   and the one with the lowest MAE on the validation windows is refitted on everything before the
#   test period.

HOUR_OF_DAY, DAY_OF_WEEK, HOURS_AHEAD = (LAG_FEATURE_NAMES.index(name) for name in ("hour of day", "day_of_week", "how_far_in_future"))
DAY_OF_YEAR = [LAG_FEATURE_NAMES.index(name) for name in ("sin(time)", "cos(time)")]
DAY_MEANS = [i for i, name in enumerate(LAG_FEATURE_NAMES) if name.startswith("day_mean_lag")]
LEVELS = DAY_MEANS + [i for i, name in enumerate(LAG_FEATURE_NAMES) if name.startswith(("same_hour_lag", "last_week_mean"))]
EDGE = CONFIG["min_share"]           # shares are kept within [EDGE, 1 - EDGE] in the offset, whose logit is otherwise infinite
RELATIVE = CONFIG["relative_inputs"]
if RELATIVE and not CONFIG["anchor_to_mean_7d"]:
    raise SystemExit("configs/logistic.json: relative_inputs needs anchor_to_mean_7d, the only place the model would see the level of %CFE")

def one_hot(values: np.ndarray, n: int) -> np.ndarray:
    return (values.astype(int)[:, None] == np.arange(n)).astype(np.float32)

def dropped() -> list[int]:
    """The columns of tree_features.py that are not used as numbers."""
    return [HOUR_OF_DAY, DAY_OF_WEEK] + (DAY_OF_YEAR if RELATIVE else [])

def design(X: np.ndarray) -> np.ndarray:
    """The features of tree_features.py with hour of day, day of week and the forecast day one-hot encoded, and with
    relative_inputs the levels relative to the window's mean (the mean of its 7 daily means) and no day of year."""
    day = (X[:, HOURS_AHEAD] - 1) // 24
    if RELATIVE:
        X = X.copy()
        X[:, LEVELS] -= X[:, DAY_MEANS].mean(axis=1, keepdims=True)
    numeric = np.delete(X, dropped(), axis=1)
    return np.hstack([numeric, one_hot(X[:, HOUR_OF_DAY], 24), one_hot(X[:, DAY_OF_WEEK], 7), one_hot(day, HORIZON_DAYS)])

def design_names(n_features: int) -> list[str]:
    names = LAG_FEATURE_NAMES + WEATHER_FEATURE_NAMES[:n_features - len(LAG_FEATURE_NAMES)]
    numeric = [name for i, name in enumerate(names) if i not in dropped()]
    return (numeric + [f"hour of day {h}" for h in range(24)] + [f"day of week {d}" for d in range(7)]
            + [f"forecast day {k}" for k in range(1, HORIZON_DAYS + 1)])

class Scaler:
    """Standardises the columns with the mean and spread of the training rows; missing values become 0."""
    def __init__(self, X: np.ndarray):
        self.mean = np.nanmean(X, axis=0)
        self.std = np.nanstd(X, axis=0)
        self.std[~(self.std > 1e-6)] = 1.0                      # constant or all-missing columns
        self.mean = np.nan_to_num(self.mean)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num((X - self.mean) / self.std).astype(np.float32)

def offset(mean_7d_cfe: np.ndarray) -> np.ndarray:
    """The logit of the 7-day mean, or 0 without anchor_to_mean_7d."""
    if not CONFIG["anchor_to_mean_7d"]:
        return np.zeros(len(mean_7d_cfe))
    p = np.clip(mean_7d_cfe / 100, EDGE, 1 - EDGE)
    return np.log(p / (1 - p))

class Logistic:
    def __init__(self, coef: np.ndarray, intercept: float):
        self.coef, self.intercept = coef, intercept

    def predict(self, X: np.ndarray, base: np.ndarray) -> np.ndarray:
        """The share, 0-1. X: standardised design; base: offset()."""
        return expit(base + self.intercept + X @ self.coef)

def fit_logistic(X: np.ndarray, y: np.ndarray, base: np.ndarray, l2: float, start: Logistic | None = None) -> Logistic:
    """Minimise mean binomial log-loss + l2 |w|^2 / 2. X: standardised design (float32); y: shares 0-1; base: offset()."""
    n, k = X.shape
    def loss_and_grad(theta):
        w, b = theta[:k], theta[k]
        z = base + b + X @ w.astype(np.float32)
        loss = -(y * log_expit(z) + (1 - y) * log_expit(-z)).mean() + l2 * w @ w / 2
        r = ((expit(z) - y) / n).astype(np.float32)
        return loss, np.r_[X.T @ r + l2 * w, r.sum()]
    theta0 = np.zeros(k + 1) if start is None else np.r_[start.coef, start.intercept]
    result = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", options=dict(maxiter=CONFIG["max_iter"]))
    return Logistic(result.x[:k], float(result.x[k]))

def fit(cfe: pd.Series, features: FeatureFn) -> tuple[Logistic, Scaler, float]:
    """The model, its scaler and the l2 strength picked on the validation period."""
    val_start, test_start, _ = utils.split_dates(pd.DatetimeIndex(cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    keep = starts.hour % CONFIG["window_step_hours"] == 0
    starts, history, actual = starts[keep], history[keep], actual[keep]
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)

    raw = design(features(starts, history))
    scaler = Scaler(raw[train])
    X, y, base = scaler(raw), np.clip(actual.ravel() / 100, 0, 1), offset(mean_7d(history).ravel())
    del raw

    best, best_mae, model, best_model = None, np.inf, None, None
    for l2 in sorted(CONFIG["l2_grid"], reverse=True):          # strongest first, each one starting from the last
        model = fit_logistic(X[train], y[train], base[train], l2, start=model)
        mae = np.abs(model.predict(X[val], base[val]) - y[val]).mean() * 100
        if mae < best_mae:
            best, best_mae, best_model = l2, mae, model
    assert best is not None
    return fit_logistic(X, y, base, best, start=best_model), scaler, best

def forecast(model: Logistic, scaler: Scaler, starts: pd.DatetimeIndex, history: np.ndarray, features: FeatureFn) -> np.ndarray:
    X = scaler(design(features(starts, history)))
    return 100 * model.predict(X, offset(mean_7d(history).ravel())).reshape(len(starts), HORIZON_HOURS)

def weather_share(model: Logistic, n_features: int) -> pd.DataFrame:
    """Each weather feature's share (%) of the total |coefficient| on the standardised features, and the share of all
    the other features together: how much the model leans on each."""
    size = pd.Series(np.abs(model.coef), index=design_names(n_features))
    weather = size[WEATHER_FEATURE_NAMES]
    shares = pd.concat([pd.Series({"lag and calendar features": size.drop(WEATHER_FEATURE_NAMES).sum()}), weather])
    return pd.DataFrame({"share of |coefficient|": shares / size.sum() * 100})

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    """Fit the chosen models, LOGIT or LOGIT_WX, on the region and forecast its test windows. The details are the weight
    of the weather features in LOGIT_WX."""
    forecasts, notes, details = {}, [], None
    for name in models:
        features = features_for(name, inputs)
        model, scaler, l2 = fit(inputs.cfe, features)
        forecasts[name] = forecast(model, scaler, inputs.starts, inputs.history, features)
        notes.append(f"{name} l2 {l2:g}")
        if name == LOGIT_WX:
            details = weather_share(model, features(inputs.starts[:1], inputs.history[:1]).shape[1])
    offset_note = "offset: logit of the 7-day mean" if CONFIG["anchor_to_mean_7d"] else "no offset"
    offset_note += ", relative inputs" if RELATIVE else ""
    return Prediction(forecasts, note=f"{', '.join(notes)} ({offset_note})", details=details)
