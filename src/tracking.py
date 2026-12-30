"""Logging a run to Weights & Biases, with --wandb: its setup, how much data it used, its main figures and its tables,
and for main.py its test forecasts, as the artifact forecasts-<run>, which benchmark.py --from-wandb can use.

Runs go to the team's project ENTITY/PROJECT, at https://forge.coreweave.com/wandb/MIMUW_TEAMPROJECT/cfe-forecast,
"""
import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any, cast

import pandas as pd
import wandb

import utils

ENTITY = "MIMUW_TEAMPROJECT"        # the team on W&B
PROJECT = "cfe-forecast"
SHARED = ["CFE_SOURCES", "HORIZON_DAYS", "HISTORY_DAYS", "START_HOUR", "TEST_MONTHS", "VAL_MONTHS", "QUANTILES", "SPECIAL_REGION"]
DATA_TOTALS = ["train_hours", "validation_hours", "test_hours", "test_forecasts"]


def add_options(parser: argparse.ArgumentParser):
    """--wandb, --wandb-name and --wandb-notes."""
    parser.add_argument("--wandb", action="store_true", help="log the run to the team's Weights & Biases project (see src/tracking.py)")
    parser.add_argument("--wandb-name", metavar="TEXT", help="with --wandb: the run's name (default: what is run, its regions and its period)")
    parser.add_argument("--wandb-notes", metavar="TEXT", help="with --wandb: what this run tries, shown with the run on W&B")


class Tracker:
    """Made at the start of a script's main, told about each region, and finished at the end. Does nothing without
    --wandb. out_dir: the run's results folder. models: the models run. params: the model settings, from configs/.
    label: what the default name of the run ends with (default: the models)."""

    def __init__(self, settings: argparse.Namespace, out_dir: Path, regions: list[str], models: list[str],
                 params: dict[str, Any] | None = None, label: str | None = None):
        self.out_dir, self.started, self.rows, self.run = out_dir, time.time(), [], None
        if not settings.wandb:
            return
        # --data is logged as data_source: "data" holds the data totals that finish adds
        config = ({"data_source" if k == "data" else k: v for k, v in vars(settings).items() if not k.startswith("wandb")}
                  | {"regions": regions, "models": models}
                  | {name.lower(): getattr(utils, name) for name in SHARED}
                  | {"data_revision": utils.data_dir().name} | (params or {}))
        self.run = wandb.init(entity=entity(), project=project(),
                              job_type=out_dir.name, notes=settings.wandb_notes, config=config,
                              name=settings.wandb_name or run_name(out_dir.name, settings, regions, label or " + ".join(models)),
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
        """Logs the data table and totals, and the figures and tables the script wrote to the top of out_dir, then ends
        the run. The tables (the scores) are files of the run, in results/ in its Files tab, and get no charts."""
        if self.run is None:
            return
        logged: dict[str, Any] = {}
        if self.rows:
            data = pd.DataFrame(self.rows)
            logged["data/regions"] = wandb.Table(dataframe=data)
            self.run.config.update({"data": {"regions_scored": len(data)} | {c: int(data[c].sum()) for c in DATA_TOTALS}})
        for figure in sorted(self.out_dir.glob("*.png")):      # not subfolders, e.g. the per-region charts in by_region/
            if self.written(figure):
                logged[f"figures/{figure.stem}"] = wandb.Image(str(figure))
        self.run.log(logged)
        files = Path(self.run.dir) / "results"
        files.mkdir(exist_ok=True)
        for table in sorted(self.out_dir.glob("*.csv")):       # not subfolders, e.g. the forecasts in forecasts/
            if self.written(table):
                # a copy in the run's own folder, so that out_dir can be deleted before an offline run is synced
                self.run.save(shutil.copy(table, files), base_path=self.run.dir, policy="now", glob=False)
        self.run.finish()

    def upload_forecasts(self, run: str, runs: dict[str, utils.Run], models: list[str]):
        """Uploads the test forecasts of every region as a new version of the artifact forecasts-<run>, e.g.
        forecasts-xgboost_weather: one table per region, as with --save-forecasts."""
        if self.run is None:
            return
        folder = Path(self.run.dir) / "forecasts"
        for region, region_run in runs.items():
            utils.save_forecasts(run, region_run, folder / f"{region}_forecasts.csv")
        artifact = wandb.Artifact(f"forecasts-{run}", type="forecasts", metadata={
            "models": models, "regions": list(runs), "start": self.run.config.get("start"), "end": self.run.config.get("end"),
            "data_revision": self.run.config.get("data_revision")})
        artifact.add_dir(str(folder))
        self.run.log_artifact(artifact)

    def download_forecasts(self, name: str) -> Path:
        """Downloads a version of a forecasts artifact, e.g. "forecasts-xgboost_weather:latest", to
        results/wandb_forecasts/<name>-<version>, and returns that folder. With --wandb the run records that it used it."""
        path = f"{entity()}/{project()}/{name}"
        artifact = self.run.use_artifact(path) if self.run is not None else wandb.Api().artifact(path)
        print(f"    {name}: version {artifact.version} of {artifact.created_at}, {', '.join(artifact.metadata.get('models', []))}",
              flush=True)
        return Path(artifact.download(root=str(utils.RESULTS_DIR / "wandb_forecasts" / artifact.name.replace(":", "-"))))


def entity() -> str:
    return os.environ.get("WANDB_ENTITY", ENTITY)

def project() -> str:
    return os.environ.get("WANDB_PROJECT", PROJECT)


def run_name(run: str, settings: argparse.Namespace, regions: list[str], label: str) -> str:
    """The default name of a run, e.g. "lightgbm · CISO, DE · 2023-01-01 to end · LightGBM + LightGBM quantile": the group, or
    benchmark (with _weather unless --no-weather), the regions, the period if --start or --end limits it, and label."""
    parts = [run.removeprefix("cfe_7day_"),
             "all regions" if settings.regions is None else ", ".join(regions) if len(regions) <= 3 else f"{len(regions)} regions"]
    if settings.start or settings.end:
        parts.append(f"{settings.start or 'start'} to {settings.end or 'end'}")
    parts.append(label)
    return " · ".join(parts)
