"""Logging a run to Weights & Biases, with --wandb: its setup, how much data it used, and its main figures.
Without --wandb, wandb is not even imported. Taken by every forecasting script (cfe_7day_*.py).

Runs go to the team's project ENTITY/PROJECT, at https://forge.coreweave.com/wandb/MIMUW_TEAMPROJECT/cfe-forecast,
one W&B run per script call, its job type the script's name. Once per machine: `wandb login`, with the API
key it asks for.
WANDB_ENTITY and WANDB_PROJECT override the defaults (e.g. a project of your own for trying things out);
WANDB_MODE=offline keeps the run in wandb/ on disk, to upload later with `wandb sync`.

What a run holds:
- config (training setup): the command-line settings with the regions actually scored, the settings shared in
  utils.py, the script's own parameters and the revision of the Hugging Face dataset it read; data.<total>, the
  totals of the data table below. W&B adds the git commit;
- data/regions (data size): one row per region: the first and last hour of %CFE used, the hours in the training,
  validation and test periods, the number of test forecasts, and the columns the script adds;
- figures/<name>: the figures the script wrote to the top of its results folder during the run.
Nothing else is logged as a metric: W&B gives every numeric metric a chart panel, which stays empty for a value
logged once, so the totals go in the config, which gets no panels.
"""
import argparse
import os
import time
from pathlib import Path
from typing import Any, cast

import pandas as pd

import utils

ENTITY = "MIMUW_TEAMPROJECT"        # the team on W&B
PROJECT = "cfe-forecast"
SHARED = ["CFE_SOURCES", "HORIZON_DAYS", "HISTORY_DAYS", "START_HOUR", "TEST_MONTHS", "VAL_MONTHS", "QUANTILES", "SPECIAL_REGION"]
DATA_TOTALS = ["train_hours", "validation_hours", "test_hours", "test_forecasts"]


def add_options(parser: argparse.ArgumentParser):
    """--wandb, --wandb-name and --wandb-notes, for a script that makes a Tracker."""
    parser.add_argument("--wandb", action="store_true", help="log the run to the team's Weights & Biases project (see src/tracking.py)")
    parser.add_argument("--wandb-name", metavar="TEXT", help="with --wandb: the run's name (default: the script, regions, period and models)")
    parser.add_argument("--wandb-notes", metavar="TEXT", help="with --wandb: what this run tries, shown with the run on W&B")


class Tracker:
    """Made at the start of a script's main, told about each region, and finished at the end. Does nothing without
    --wandb. out_dir: the script's results folder, named after the script. params: the script's own settings."""

    def __init__(self, settings: argparse.Namespace, out_dir: Path, regions: list[str], params: dict[str, Any] | None = None):
        self.out_dir, self.started, self.rows, self.run = out_dir, time.time(), [], None
        if not settings.wandb:
            return
        import wandb
        config = ({k: v for k, v in vars(settings).items() if not k.startswith("wandb")} | {"regions": regions}
                  | {name.lower(): getattr(utils, name) for name in SHARED}
                  | {"data_revision": utils.GET_DATA_DIR().name} | (params or {}))
        self.run = wandb.init(entity=os.environ.get("WANDB_ENTITY", ENTITY), project=os.environ.get("WANDB_PROJECT", PROJECT),
                              job_type=out_dir.name, name=settings.wandb_name or run_name(out_dir.name, settings, regions),
                              notes=settings.wandb_notes, config=config,
                              dir=os.environ.get("WANDB_DIR", utils.ROOT))

    def region(self, region: str, cfe: pd.Series, test_forecasts: int, **extra):
        """Records how much data a region had. extra: more columns for its row, such as the trees chosen."""
        if self.run is None:
            return
        index = cast(pd.DatetimeIndex, cfe.index)
        val_start, test_start, test_end = utils.split_dates(index)
        self.rows.append({"region": region, "first_hour": str(index[0]), "last_hour": str(index[-1]),
                          "train_hours": int((index < val_start).sum()),
                          "validation_hours": int(((index >= val_start) & (index < test_start)).sum()),
                          "test_hours": int(((index >= test_start) & (index < test_end)).sum()),
                          "test_forecasts": test_forecasts} | extra)

    def written(self, path: Path) -> bool:
        """Whether the script wrote path during this run, and not an earlier run."""
        return path.exists() and path.stat().st_mtime >= self.started

    def finish(self):
        """Logs the data table and totals and the figures the script wrote to the top of out_dir, then ends the run."""
        if self.run is None:
            return
        import wandb
        logged: dict[str, Any] = {}
        if self.rows:
            data = pd.DataFrame(self.rows)
            logged["data/regions"] = wandb.Table(dataframe=data)
            self.run.config.update({"data": {"regions_scored": len(data)} | {c: int(data[c].sum()) for c in DATA_TOTALS}})
        for figure in sorted(self.out_dir.glob("*.png")):      # not subfolders, e.g. the per-region charts of cfe_7day_weather.py
            if self.written(figure):
                logged[f"figures/{figure.stem}"] = wandb.Image(str(figure))
        self.run.log(logged)
        self.run.finish()


def run_name(script: str, settings: argparse.Namespace, regions: list[str]) -> str:
    """The default name of a run, e.g. "baseline · CISO, DE · 2023-01-01 to end · XGBoost + LightGBM": the script,
    the regions, the period if --start or --end limits it, and the models if the script has --models."""
    parts = [script.removeprefix("cfe_7day_"),
             "all regions" if settings.regions is None else ", ".join(regions) if len(regions) <= 3 else f"{len(regions)} regions"]
    if settings.start or settings.end:
        parts.append(f"{settings.start or 'start'} to {settings.end or 'end'}")
    if getattr(settings, "models", None):
        parts.append(" + ".join(settings.models))
    return " · ".join(parts)
