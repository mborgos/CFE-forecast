"""The figures, and which of them each run gets (FIGURES)."""
from pathlib import Path
from typing import NamedTuple
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import utils
from utils import (CALIBRATED, CHRONOS, CHRONOS3, CHRONOS3_WX, CHRONOS_7D, CHRONOS_SMALL, CHRONOS_WX, HISTORY_HOURS,
                   HORIZON_DAYS, HORIZON_HOURS, INTERVAL, LAST_DAY, LGB, LGB_Q, LGB_Q_WX, LGB_WX, MEAN_7D, REGION_TZ,
                   SPECIAL_REGION, START_HOUR, TFT, TFT_Q, TFT_Q_WX, TFT_WX, XGB, XGB_WX, Run, shown_path, to_local)


# One fixed colour per model, in every chart. A model's calibrated intervals (chronos with weather) are drawn
# in the model's colour.
COLORS = {LAST_DAY: "#2a78d6", MEAN_7D: "#eb6834",
          XGB: "#1baf7a", XGB_WX: "#6a4ce2",
          LGB: "#8a4fd0", LGB_Q: "#d4417a", LGB_WX: "#8f2424", LGB_Q_WX: "#8f2424",
          CHRONOS: "#7a6000", CHRONOS_7D: "#7a6000", CHRONOS_SMALL: "#881177", CHRONOS_WX: "#005588",
          CHRONOS3: "#c77c02", CHRONOS3_WX: "#2a9d8f",
          TFT: "#0f9bb5", TFT_Q: "#b8860b", TFT_WX: "#fc3096", TFT_Q_WX: "#fc3096"}
COLORS |= {m + CALIBRATED: COLORS[m] for m in (CHRONOS, CHRONOS_WX, CHRONOS3, CHRONOS3_WX)}
LINESTYLES = {CHRONOS_7D: "--"}       # models drawn with a non-solid line: here the same model as Chronos-2, given less history
INK, MUTED, AXIS, GRID, SURFACE = "#52514e", "#898781", "#c3c2b7", "#e1e0d9", "#fcfcfb"
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10, "text.color": "#0b0b0b",
    "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False,
}

def setup():
    plt.switch_backend("Agg")           # figures are written to files, no windows
    plt.style.use(STYLE)

def save_figure(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", shown_path(path))


# --- One region -------------------------------------------------------------------------------
def plot_example(run: Run, models: list[str], band: str | None = None):
    """band: the model whose interval is drawn, if the run has its quantiles."""
    region, starts = run.inputs.region, run.inputs.starts
    i = len(starts) // 2                                            # the forecast in the middle of the test period
    past = pd.date_range(end=starts[i], periods=HISTORY_HOURS + 1, freq="h")[:-1]
    future = pd.date_range(starts[i], periods=HORIZON_HOURS, freq="h")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    if band in run.quantiles:
        q = run.quantiles[band][i]
        ax.fill_between(future, q[:, 0], q[:, -1], color=COLORS[band], alpha=0.15, linewidth=0, label=f"{band} {INTERVAL}% interval")
    ax.plot(past.append(future), np.r_[run.inputs.history[i], run.inputs.actual[i]], color=INK, label="actual")
    for name in models:
        ax.plot(future, run.forecasts[name][i], color=COLORS[name], linestyle=LINESTYLES.get(name, "-"), label=name)
    tz = REGION_TZ.get(region, "UTC")
    ax.axvline(starts[i], color=MUTED, linewidth=1)
    ax.annotate(f"forecast start, {to_local(region, starts[i:i + 1])[0]:%H:%M %Z}" + (f" ({starts[i]:%H:%M} UTC)" if tz != "UTC" else ""),
                (starts[i], 1), xycoords=("data", "axes fraction"), xytext=(5, -3),
                textcoords="offset points", va="top", color=MUTED, fontsize=9)
    # the data are in UTC (matplotlib reads tz-naive times as UTC); the axis shows the region's clock
    ax.xaxis.set_major_locator(mdates.DayLocator(tz=tz))                          # local midnight
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=tz))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18], tz=tz))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%H", tz=tz))
    ax.tick_params(axis="x", which="minor", labelsize=7.5)
    ax.tick_params(axis="x", which="major", length=8, pad=12)                      # dates below the hours
    ax.margins(x=0, y=0.12)
    ax.set_xlabel(f"local time ({tz}): hours, then the date at each midnight")
    ax.set_ylabel("%CFE")
    ax.set_title(f"{region}: one forecast and the 7 days of history it is built from", pad=28)
    ax.legend(ncol=7, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    return fig

def clock_labels(region: str, starts: pd.DatetimeIndex, offsets: np.ndarray) -> tuple[list[str], str]:
    """Tick labels for hours after the forecast start: the UTC time of day and, unless the region
    is on UTC, its local time on a second line, plus the note for the axis label. Every scored forecast starts at
    START_HOUR UTC, so UTC is exact. Local time is shown in the offset most test hours had; the note gives the
    share of hours in another offset (daylight saving time)."""
    base_time = pd.Timestamp("2000-01-01") + pd.Timedelta(hours=START_HOUR)
    utc = [f"{(base_time + pd.Timedelta(hours=int(h))):%H}" for h in offsets]
    if REGION_TZ.get(region, "UTC") == "UTC":
        return utc, "time of day of the target, UTC"
    target = to_local(region, utils.target_times(starts))
    offset = pd.Series(target.map(lambda t: t.utcoffset()))
    main = offset.mode()[0]
    name = target[np.flatnonzero(offset == main)[0]].strftime("%Z")
    fmt = "%H" if main % pd.Timedelta(hours=1) == pd.Timedelta(0) else "%H:%M"      # e.g. Adelaide, UTC+10:30
    local = [f"{(base_time + pd.Timedelta(hours=int(h)) + main):{fmt}}" for h in offsets]
    note = f"time of day of the target: UTC above, {name} below"
    for other, share in offset.value_counts(normalize=True).drop(main).items():
        diff = (other - main) / pd.Timedelta(hours=1)
        other_name = target[np.flatnonzero(offset == other)[0]].strftime("%Z")
        note += (f"; {share:.0%} of the test hours were in {other_name}, "
                 f"{abs(diff):g} hour{'s' if abs(diff) != 1 else ''} {'later' if diff > 0 else 'earlier'}")
    return [f"{u}\n{l}" for u, l in zip(utc, local)], note

def plot_error_by_hour(run: Run, models: list[str]):
    """Error by hour ahead, against the time of day of the target, in UTC and the region's local time."""
    region, actual = run.inputs.region, run.inputs.actual
    offsets = np.arange(HORIZON_HOURS)                      # hours from the forecast start to the target time
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for name in models:
        ax.plot(offsets, np.abs(run.forecasts[name] - actual).mean(axis=0), color=COLORS[name],
                linestyle=LINESTYLES.get(name, "-"), label=name)
    ax.set_xlim(0, HORIZON_HOURS)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    for k in range(HORIZON_DAYS + 1):
        ax.axvline(24 * k, color=GRID, linewidth=0.8, zorder=0)                     # 00:00 UTC
    for k in range(HORIZON_DAYS):
        ax.annotate(f"day {k + 1}", (24 * k + 12, 1), xycoords=("data", "axes fraction"), xytext=(0, -4),
                    textcoords="offset points", ha="center", va="top", color=MUTED, fontsize=9)
    ticks = np.arange(0, HORIZON_HOURS + 1, 6)
    labels, note = clock_labels(region, run.inputs.starts, ticks)
    if max(len(line) for label in labels for line in label.split("\n")) > 2:        # e.g. 10:30: every 12 h
        ticks, labels = ticks[::2], labels[::2]
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel(note)
    ax.set_ylabel("MAE (pp)")
    ax.set_title(f"{region}: error by hour ahead, {len(actual)} forecasts")
    ax.legend(loc="lower right", ncol=4)
    return fig

def hour_axis(ax, every: int = 3, minutes: bool = True):
    ticks = range(0, 24, every)
    ax.set_xlim(0, 23)
    ax.set_xticks(ticks, [f"{h:02d}:00" if minutes else f"{h:02d}" for h in ticks])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ax.grid(axis="x")

def plot_error_by_hour_of_day(region: str, mae: pd.DataFrame, n_forecasts: int):
    """mae: utils.error_by_hour_of_day of the region, one line per model."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for name in mae.index:
        ax.plot(mae.columns, mae.loc[name], color=COLORS[name], label=name)
    hour_axis(ax)
    ax.set_xlabel(f"hour of day of the target, local time ({REGION_TZ.get(region, 'UTC')})")
    ax.set_ylabel("MAE (pp)")
    ax.set_title(f"{region}: error by hour of day, all 7 forecast days of {n_forecasts} forecasts", pad=28)
    ax.legend(ncol=len(mae.index), loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    return fig


# --- All regions ------------------------------------------------------------------------------
def plot_regions(summary: pd.DataFrame, models: list[str]):
    """summary: utils.summary_table."""
    order = summary.sort_values(MEAN_7D).index # hardest region at the top
    ypos = np.arange(len(order))
    shown = summary.loc[order, models]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hlines(ypos, shown.min(axis=1), shown.max(axis=1), color=AXIS, linewidth=1.5, zorder=1)
    for name in models:
        ax.plot(shown[name], ypos, "o", color=COLORS[name], markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=2)
    ax.set_yticks(ypos, order)
    ax.set_xlim(0, None)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MAE over the 7-day window (pp)")
    ax.set_title("All regions: error over the whole window")
    ax.legend(loc="lower right")
    return fig

def plot_regions_by_hour_of_day(by_hour: dict[str, pd.DataFrame], models: list[str], ncols: int = 4):
    """by_hour: utils.error_by_hour_of_day of each region; one panel per region."""
    regions = sorted(by_hour)
    nrows = -(-len(regions) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.1 * nrows + 1), sharex=True, squeeze=False, layout="constrained")
    for i, (ax, region) in enumerate(zip(axes.flat, regions)):
        for name in models:
            ax.plot(by_hour[region].columns, by_hour[region].loc[name], color=COLORS[name], linewidth=1.5, label=name)
        hour_axis(ax, every=6, minutes=False)
        ax.tick_params(labelbottom=i + ncols >= len(regions))   # hour labels on the bottom panel of each column
        ax.set_title(f"{region}  ({REGION_TZ.get(region, 'UTC')})", fontsize=10)
    for ax in axes.flat[len(regions):]:
        ax.set_visible(False)
    # the figure title is the legend's title, so that the layout places both without overlap
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper left", ncol=len(models), alignment="left",
               title="All regions: error by hour of day, local time (each panel on its own scale)",
               title_fontproperties=dict(size=12, weight="bold"))
    fig.supxlabel("hour of day of the target, local time", fontsize=10, color=INK)
    fig.supylabel("MAE (pp)", fontsize=10, color=INK)
    return fig


# --- The figures of each run ------------------------------------------------------------------
class Figures(NamedTuple):
    """The models that each figure of a run shows, to keep it readable; None: all. Models that were not run are left out."""
    example: tuple[str, ...] | None = None          # the example forecast of SPECIAL_REGION
    band: str | None = None                         # the model whose interval the example forecast shows
    regions: tuple[str, ...] | None = None          # the error of every region
    hour_ahead: tuple[str, ...] | None = None       # the error by hour ahead
    hour_of_day: tuple[str, ...] | None = None      # the error by hour of day, not with --no-weather
    every_region: bool = False                      # error charts of every region in by_region/, not only of SPECIAL_REGION

# By run: the model group, or benchmark, with _weather unless it is run with --no-weather. The benchmark shows one model of
# each group, so that their lines can be told apart: every model is in its tables.
BENCHMARK = (MEAN_7D, XGB, LGB, CHRONOS, TFT)
BENCHMARK_WX = (MEAN_7D, XGB_WX, LGB_WX, CHRONOS_WX, TFT_WX)
FIGURES = {
    "xgboost": Figures(),
    "lightgbm": Figures(band=LGB_Q),
    "chronos": Figures(example=(MEAN_7D, CHRONOS, CHRONOS_SMALL), band=CHRONOS, regions=(MEAN_7D, CHRONOS, CHRONOS_SMALL)),
    "tft": Figures(example=(MEAN_7D, TFT, TFT_Q), band=TFT_Q, regions=(MEAN_7D, TFT, TFT_Q)),
    "chronos3": Figures(band=CHRONOS3),
    "benchmark": Figures(example=BENCHMARK, regions=BENCHMARK, hour_ahead=BENCHMARK),
    "xgboost_weather": Figures(regions=(MEAN_7D, XGB, XGB_WX), hour_of_day=(MEAN_7D, XGB, XGB_WX), every_region=True),
    "lightgbm_weather": Figures(example=(MEAN_7D, LGB, LGB_WX), band=LGB_Q_WX, regions=(MEAN_7D, LGB, LGB_WX),
                                hour_ahead=(LAST_DAY, MEAN_7D, LGB, LGB_WX), hour_of_day=(MEAN_7D, LGB, LGB_WX), every_region=True),
    "chronos_weather": Figures(example=(MEAN_7D, CHRONOS, CHRONOS_WX), band=CHRONOS_WX + CALIBRATED,
                               regions=(MEAN_7D, CHRONOS, CHRONOS_WX), hour_ahead=(MEAN_7D, CHRONOS, CHRONOS_WX),
                               hour_of_day=(MEAN_7D, CHRONOS, CHRONOS_WX)),
    "tft_weather": Figures(example=(MEAN_7D, TFT, TFT_WX), band=TFT_Q_WX, regions=(MEAN_7D, TFT, TFT_WX),
                           hour_ahead=(MEAN_7D, TFT, TFT_WX), hour_of_day=(MEAN_7D, TFT, TFT_WX)),
    "chronos3_weather": Figures(band=CHRONOS3_WX + CALIBRATED),
    "benchmark_weather": Figures(example=BENCHMARK_WX, regions=BENCHMARK_WX, hour_ahead=BENCHMARK_WX, hour_of_day=BENCHMARK_WX),
}

VERSION_COLORS = ["#984ea3", "#4daf4a", "#a65628", "#e7298a", "#666666", "#e6ab02"]     # away from the naive models' blue and orange

def show_too(run_name: str, models: list[str]):
    """Adds models to every figure of run_name that shows chosen models, each in a colour of its own: the versions of a
    group that benchmark.py --from-wandb compares, e.g. "v1: Chronos-2" and "v2: Chronos-2"."""
    for i, model in enumerate(models):
        COLORS.setdefault(model, VERSION_COLORS[i % len(VERSION_COLORS)])
    figures = FIGURES[run_name]
    FIGURES[run_name] = figures._replace(**{field: chosen + tuple(models) for field, chosen in figures._asdict().items()
                                            if field in ("example", "regions", "hour_ahead", "hour_of_day") and chosen is not None})

def save_figures(run_name: str, runs: dict[str, Run], models: list[str], summary: pd.DataFrame,
                 by_hour: dict[str, pd.DataFrame], out_dir: Path):
    """Draw and save the figures of a run. models: the models scored, in order; summary: utils.summary_table;
    by_hour: utils.error_by_hour_of_day of each region, empty with --no-weather."""
    setup()
    figures = FIGURES[run_name]
    def shown(chosen: tuple[str, ...] | None) -> list[str]:
        return [m for m in models if chosen is None or m in chosen]

    for region, run in runs.items():
        if figures.every_region:
            save_figure(plot_error_by_hour(run, shown(figures.hour_ahead)), out_dir / "by_region" / f"{region}_error_by_hour.png")
            save_figure(plot_error_by_hour_of_day(region, by_hour[region].loc[shown(figures.hour_of_day)], len(run.inputs.starts)),
                        out_dir / "by_region" / f"{region}_error_by_hour_of_day.png")
        elif region == SPECIAL_REGION:
            save_figure(plot_error_by_hour(run, shown(figures.hour_ahead)), out_dir / f"{region}_error_by_hour.png")
        if region == SPECIAL_REGION:
            save_figure(plot_example(run, shown(figures.example), figures.band), out_dir / f"{region}_example_forecast.png")
    save_figure(plot_regions(summary, shown(figures.regions)), out_dir / "all_regions_mae.png")
    if by_hour:
        save_figure(plot_regions_by_hour_of_day(by_hour, shown(figures.hour_of_day)), out_dir / "all_regions_error_by_hour_of_day.png")
