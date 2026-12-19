"""7-day %CFE forecasts with support vector regression (SVR)
A kernel SVR needs memory and time that grow with the square of the number of training rows, far too
much for the ~10^6 rows here. So the RBF kernel is approximated with the Nystroem method (Williams and
Seeger, 2001): the rows are mapped to n_components features whose dot products approximate the
kernel, and a linear SVR is fitted on them. With "kernel": "linear" the linear SVR is fitted on the
features directly.
The hyperparameters are in configs/svm.json.
"""
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVR
import utils
from models.naive import mean_7d
from models.tree_features import LAG_FEATURE_NAMES, FeatureFn, features_for
from utils import HORIZON_DAYS, HORIZON_HOURS, Prediction, RegionInputs, load_config

CONFIG = load_config("svm")

# - What it predicts: the correction to the 7-day mean. The forecast is the 7-day mean plus that correction
# - Loss: the epsilon-insensitive loss, an absolute error that ignores errors under epsilon (in pp), plus
#   |w|^2 / (2 C). The target is divided by its spread on the training rows, so that C means the same in
#   every region; epsilon is converted with it.
# - Features: the 46 lag features of tree_features.py (and its 11 weather features), with hour of day,
#   day of week and the forecast day one-hot encoded, as a linear model cannot use them as numbers.
#   With "relative_inputs", the features that are levels of %CFE (the daily means, the same hour on the
#   last 7 days and their mean) are taken relative to the mean of the window's history, and the day of
#   year is left out, as in TFT. Every column is standardised on the training rows; missing weather
#   becomes 0, its mean.
# - Training: on forecasts starting every window_step_hours hours of the day, before the test period, of
#   which at most max_train_rows rows, drawn at random. Each C in c_grid is fitted on the windows whose
#   targets end before the validation period, and the one with the lowest MAE on the validation windows
#   is refitted on everything before the test period.

HOUR_OF_DAY, DAY_OF_WEEK, HOURS_AHEAD = (LAG_FEATURE_NAMES.index(name) for name in ("hour of day", "day_of_week", "how_far_in_future"))
DAY_OF_YEAR = [LAG_FEATURE_NAMES.index(name) for name in ("sin(time)", "cos(time)")]
DAY_MEANS = [i for i, name in enumerate(LAG_FEATURE_NAMES) if name.startswith("day_mean_lag")]
LEVELS = DAY_MEANS + [i for i, name in enumerate(LAG_FEATURE_NAMES) if name.startswith(("same_hour_lag", "last_week_mean"))]
RELATIVE = CONFIG["relative_inputs"]
if CONFIG["kernel"] not in ("rbf", "linear"):
    raise SystemExit(f'configs/svm.json: kernel must be "rbf" or "linear", not "{CONFIG["kernel"]}"')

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

class Scaler:
    """Standardises the columns with the mean and spread of the training rows; missing values become 0."""
    def __init__(self, X: np.ndarray):
        self.mean = np.nan_to_num(np.nanmean(X, axis=0))
        self.std = np.nanstd(X, axis=0)
        self.std[~(self.std > 1e-6)] = 1.0                      # constant or all-missing columns

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num((X - self.mean) / self.std).astype(np.float32)

class SVR:
    """Standardised features -> Nystroem map (rbf only) -> linear SVR of the scaled correction to the 7-day mean."""
    def __init__(self, scaler: Scaler, kernel_map: Nystroem | None, svr: LinearSVR, y_scale: float):
        self.scaler, self.kernel_map, self.svr, self.y_scale = scaler, kernel_map, svr, y_scale

    def correction(self, raw: np.ndarray, batch: int = 50_000) -> np.ndarray:
        """The correction to the 7-day mean (pp) for rows of design(), in batches to keep the kernel features small."""
        out = np.empty(len(raw))
        for i in range(0, len(raw), batch):
            Z = self.scaler(raw[i:i + batch])
            if self.kernel_map is not None:
                Z = self.kernel_map.transform(Z)
            out[i:i + batch] = self.svr.predict(Z) * self.y_scale
        return out

def make_svr(C: float, epsilon: float) -> LinearSVR:
    return LinearSVR(C=C, epsilon=epsilon, loss="epsilon_insensitive", dual=True, max_iter=CONFIG["max_iter"],
                     tol=1e-3, random_state=0)

def fit(cfe: pd.Series, features: FeatureFn) -> tuple[SVR, float]:
    """The model and the C picked on the validation period."""
    val_start, test_start, _ = utils.split_dates(pd.DatetimeIndex(cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    keep = starts.hour % CONFIG["window_step_hours"] == 0
    starts, history, actual = starts[keep], history[keep], actual[keep]
    raw = design(features(starts, history))
    y = (actual - mean_7d(history)).ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)

    rng = np.random.default_rng(0)
    rows = rng.permutation(len(y))[:CONFIG["max_train_rows"]]           # the rows the final model is fitted on
    fit_rows = rows[train[rows]]                                        # those of them before the validation period
    val_rows = np.flatnonzero(val)

    def build(rows: np.ndarray) -> tuple[Scaler, Nystroem | None, np.ndarray, float]:
        scaler = Scaler(raw[rows])
        Z = scaler(raw[rows])
        kernel_map = None
        if CONFIG["kernel"] == "rbf":
            kernel_map = Nystroem(kernel="rbf", gamma=CONFIG["gamma"], n_components=CONFIG["n_components"], random_state=0)
            Z = kernel_map.fit_transform(Z)
        return scaler, kernel_map, Z, float(np.std(y[rows]))

    scaler, kernel_map, Z, y_scale = build(fit_rows)
    epsilon = CONFIG["epsilon"] / y_scale
    best, best_mae = None, np.inf
    for C in CONFIG["c_grid"]:
        model = SVR(scaler, kernel_map, make_svr(C, epsilon).fit(Z, y[fit_rows] / y_scale), y_scale)
        mae = np.abs(model.correction(raw[val_rows]) - y[val_rows]).mean()
        if mae < best_mae:
            best, best_mae = C, mae
    assert best is not None

    scaler, kernel_map, Z, y_scale = build(rows)
    svr = make_svr(best, CONFIG["epsilon"] / y_scale).fit(Z, y[rows] / y_scale)
    return SVR(scaler, kernel_map, svr, y_scale), best

def forecast(model: SVR, starts: pd.DatetimeIndex, history: np.ndarray, features: FeatureFn) -> np.ndarray:
    correction = model.correction(design(features(starts, history))).reshape(len(starts), HORIZON_HOURS)
    return np.clip(mean_7d(history) + correction, 0, 100)

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    """Fit the chosen models, SVM or SVM_WX, on the region and forecast its test windows."""
    forecasts, notes = {}, []
    for name in models:
        features = features_for(name, inputs)
        model, C = fit(inputs.cfe, features)
        forecasts[name] = forecast(model, inputs.starts, inputs.history, features)
        notes.append(f"{name} C {C:g}")
    settings = f"{CONFIG['kernel']} kernel" + (f", {CONFIG['n_components']} components" if CONFIG["kernel"] == "rbf" else "")
    settings += ", relative inputs" if RELATIVE else ""
    return Prediction(forecasts, note=f"{', '.join(notes)} ({settings})")
