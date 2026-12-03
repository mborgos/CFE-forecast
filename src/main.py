"""
  baseline      naive baselines, XGBoost, LightGBM and LightGBM quantile on %CFE lags   (configs/baseline.json)
  weather       XGBoost on lags against XGBoost on lags + GFS weather                 (configs/baseline.json)
  tft           Temporal Fusion Transformer: train | evaluate | forecast               (configs/tft.json)
  carboncast    two-tier CarbonCast: train | evaluate | forecast | retrain-tier2       (configs/carboncast.json)
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import plots
import utils
from report import RegionResult, Table, write_report
from utils import NAIVE, QUANTILES, show

RESULTS = {"baseline": "cfe_7day_baseline", "weather": "cfe_7day_weather", "tft": "cfe_7day_tft", "carboncast": "cfe_7day_carboncast"}
SAVED_MODEL = {"tft": "tft_model.pt", "carboncast": "carboncast_models.pt"}
BASELINE_MODELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "lightgbm-quantile": "LightGBM quantile"}   # --models names

def out_dir(model: str) -> Path:
    return utils.RESULTS_DIR / RESULTS[model]

def naive(history: np.ndarray) -> dict[str, np.ndarray]:
    return {name: f(history) for name, f in NAIVE.items()}

# --- Models trained and scored in one run: baseline, weather ---------------------------------
def run_baseline(s: argparse.Namespace):
    import cfe_7day_baseline as model
    cfg = model.Config.load(s.config)
    learned = [m for m in model.LEARNED if s.models is None or m in {BASELINE_MODELS[c] for c in s.models}]
    results: dict[str, RegionResult] = {}
    for region in utils.find_regions(s.regions):
        t0 = time.time()
        cfe = utils.load_region(region, s.start, s.end)
        _, test_start, test_end = utils.split_dates(cfe)
        starts, history, actual = utils.make_windows(cfe)
        forecasts, quantiles, trees = model.run_models(cfe, starts, history, learned, cfg)
        results[region] = RegionResult(starts, history, actual, forecasts, quantiles)
        print(f"{region}: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, {len(starts)} forecasts, "
              + (f"trees {', '.join(trees)}, " if trees else "") + f"{time.time() - t0:.0f}s")
    write_report(results, out_dir("baseline"), learned, quantile_model="LightGBM quantile" if "LightGBM quantile" in learned else None,
                 save_forecasts=s.save_forecasts)

def run_weather(s: argparse.Namespace):
    import cfe_7day_weather as model
    cfg = model.Config.load(s.config)
    results: dict[str, RegionResult] = {}
    tables: list[Table] = []
    for region in utils.find_regions(s.regions, weather=True):
        t0 = time.time()
        cfe = utils.load_region(region, s.start, s.end)
        weather = utils.load_weather(region)
        if weather.missing_runs:
            print(f"{region}: GFS run missing from the download, treated as missing: {', '.join(weather.missing_runs)}")
        _, test_start, test_end = utils.split_dates(cfe)
        starts, history, actual = utils.make_windows(cfe)
        forecasts, fitted, uncovered = model.run_models(cfe, weather, starts, history, cfg)
        results[region] = RegionResult(starts, history, actual, forecasts)
        trees = ", ".join(f"{name} {[m.n_estimators for m in ms.values()]}" for name, ms in fitted.items())
        print(f"{region}: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, {len(starts)} forecasts, "
              + (f"no weather for {uncovered:.1f}% of test hours, " if uncovered else "") + f"trees {trees}, {time.time() - t0:.0f}s")
        if region == utils.SPECIAL_REGION:
            tables.append(Table(f"{region}: {model.WEATHER}, share of the total gain (%)", f"{region}_weather_importance.csv",
                                model.weather_importance(fitted[model.WEATHER]), decimals=1))
    write_report(results, out_dir("weather"), [model.LAGS, model.WEATHER], comparisons=[(model.WEATHER, model.LAGS)],
                 plot_models=["7-day mean", model.LAGS, model.WEATHER], by_region=True, save_forecasts=s.save_forecasts, tables=tables)

# --- Models saved after training: tft, carboncast --------------------------------------------
def evaluate_tft(model, m, regions, save_forecasts: bool):
    test, importance = model.test_forecasts(m, regions)
    median = QUANTILES.index(0.5)
    results = {region: RegionResult(t["starts"], t["history"], t["actual"], naive(t["history"]) | {"TFT": t["quantiles"][..., median]}, t["quantiles"])
               for region, t in test.items()}
    write_report(results, out_dir("tft"), ["TFT"], quantile_model="TFT", save_forecasts=save_forecasts,
                 other_results=[RESULTS["baseline"], RESULTS["weather"], RESULTS["carboncast"]],
                 tables=[Table("TFT: mean variable selection weights over the test forecasts (%)", "variable_importance.csv",
                               importance, decimals=1, view=lambda d: d * 100)],
                 figures={"variable_importance.png": plots.plot_variable_importance(importance)})

def run_tft(s: argparse.Namespace):
    import cfe_7day_tft as model
    if s.command == "train":
        m = model.train_model(model.Config.load(s.config), s.regions, s.start, s.end, s.device)
        model.save_model(m, s.model)
        if not s.no_evaluate:
            evaluate_tft(model, m, None, s.save_forecasts)
    elif s.command == "evaluate":
        evaluate_tft(model, model.load_model(s.model, s.device), s.regions, s.save_forecasts)
    else:
        save_forecast("tft", s, model.forecast(model.load_model(s.model, s.device), s.region, s.at), ["forecast", "actual"])

def evaluate_carboncast(model, models, regions, save_forecasts: bool):
    names = list(regions) if regions else list(models)
    unknown = [r for r in names if r not in models]
    if unknown:
        raise SystemExit(f"No model for {', '.join(unknown)}; there are models for {', '.join(models)}.")
    results: dict[str, RegionResult] = {}
    for name in names:
        t = model.test_forecasts(models[name])
        tier1 = utils.forecast_table(t["starts"], t["actual"], {})
        for k, source in enumerate(t["sources"]):
            tier1[f"{source} actual (MW)"] = t["gen_actual"][..., k].ravel()
            tier1[f"{source} forecast (MW)"] = t["gen_forecast"][..., k].ravel()
        results[name] = RegionResult(
            t["starts"], t["history"], t["actual"], naive(t["history"]) | t["forecasts"],
            tables=[Table("Tier 1: error of the source forecasts over the 7-day window", "tier1_scores_by_day.csv",
                          utils.score_sources(t["gen_actual"], t["gen_forecast"], t["sources"]), decimals=1,
                          view=lambda d: d["all"].unstack("metric"))],
            forecast_tables={f"{name}_tier1_forecasts.csv": tier1})
        mae = {k: np.abs(f - t["actual"]).mean() for k, f in t["forecasts"].items()}
        print(f"{name}: {len(t['starts'])} test forecasts, MAE {mae[model.TWO_TIER]:.2f} pp (tier 1 only {mae[model.TIER1_ONLY]:.2f})")
    write_report(results, out_dir("carboncast"), [model.TIER1_ONLY, model.TWO_TIER], save_forecasts=save_forecasts,
                 other_results=[RESULTS["baseline"], RESULTS["weather"], RESULTS["tft"]])

def run_carboncast(s: argparse.Namespace):
    import cfe_7day_carboncast as model
    if s.command == "train":
        models = model.train_model(model.Config.load(s.config), s.regions, s.start, s.end, s.device)
        model.save_model(models, s.model)
        if not s.no_evaluate:
            evaluate_carboncast(model, models, None, s.save_forecasts)
    elif s.command == "evaluate":
        evaluate_carboncast(model, model.load_model(s.model, s.device), s.regions, s.save_forecasts)
    elif s.command == "retrain-tier2":
        models, cfg = model.load_model(s.model, s.device), model.Config.load(s.config)
        for name in s.regions or list(models):
            if name not in models:
                raise SystemExit(f"No model for {name}; there are models for {', '.join(models)}.")
            models[name] = model.retrain_tier2(models[name], cfg, s.device)
        model.save_model(models, s.out or s.model)
        evaluate_carboncast(model, models, s.regions, s.save_forecasts)
    else:
        models = model.load_model(s.model, s.device)
        if s.region not in models:
            raise SystemExit(f"No model for {s.region}; there are models for {', '.join(models)}.")
        save_forecast("carboncast", s, model.forecast(models[s.region], s.at), ["forecast", "tier 1 only", "actual"])

def save_forecast(name: str, s: argparse.Namespace, table: pd.DataFrame, shown: list[str]):
    """The forecast command's output: the table as a CSV, and its daily means in the terminal."""
    out = Path(s.out) if s.out else out_dir(name) / "forecasts" / f"{s.region}_forecast_{table.index[0]:%Y%m%d%H}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, float_format="%.3f")
    daily = table.groupby((table["hours ahead"] - 1) // 24 + 1)[shown].mean().rename_axis("day")
    show(f"{s.region}: forecast from {table.index[0]} (daily mean %CFE)", daily, decimals=1)
    print("saved", utils.shown_path(out))

# --- Command line -----------------------------------------------------------------------------
def parse_settings(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a 7-day %CFE forecast model. `python src/main.py MODEL -h` for its options.")
    models = p.add_subparsers(dest="model_name", required=True, metavar="MODEL")

    b = models.add_parser("baseline", help="naive baselines, XGBoost, LightGBM and LightGBM quantile on %%CFE lags")
    utils.add_data_options(b)
    b.add_argument("--models", nargs="+", choices=list(BASELINE_MODELS), metavar="MODEL",
                   help=f"learned models to run, from: {', '.join(BASELINE_MODELS)} (default: all)")
    w = models.add_parser("weather", help="XGBoost on lags against XGBoost on lags + GFS weather")
    utils.add_data_options(w, regions="every region with electricity and weather data")
    for q, name in ((b, "baseline"), (w, "baseline")):
        q.add_argument("--config", metavar="JSON", help=f"settings file (default: configs/{name}.json)")

    for name, title, extra in (("tft", "Temporal Fusion Transformer, one model for all regions", []),
                               ("carboncast", "two-tier CarbonCast: generation of each source, then %%CFE", ["retrain-tier2"])):
        m = models.add_parser(name, help=title)
        sub = m.add_subparsers(dest="command", required=True, metavar="COMMAND")
        t = sub.add_parser("train", help="train, save the model and score it on the test periods")
        utils.add_data_options(t, regions="every region with enough electricity and weather data")
        t.add_argument("--config", metavar="JSON", help=f"settings file (default: configs/{name}.json)")
        t.add_argument("--no-evaluate", action="store_true", help="only train and save the model")
        e = sub.add_parser("evaluate", help="score the saved model on the test periods it held out, without training")
        e.add_argument("--regions", nargs="+", metavar="REGION", help="regions to score (default: every region of the model)")
        utils.add_save_forecasts(e)
        f = sub.add_parser("forecast", help="forecast the next 168 h of one region with the saved model")
        f.add_argument("region")
        f.add_argument("--at", type=utils.date, metavar="TIME",
                       help="forecast start (default: right after the end of the data); "
                            + ("any whole hour" if name == "tft" else "00 UTC of a day"))
        f.add_argument("--out", metavar="CSV", help=f"where to save it (default: results/{RESULTS[name]}/forecasts/<REGION>_forecast_<START>.csv)")
        group = [t, e, f]
        if "retrain-tier2" in extra:
            r = sub.add_parser("retrain-tier2", help="retrain tier 2 on the saved tier-1 forecasts, with the tier-2 settings of --config; save and score")
            r.add_argument("--regions", nargs="+", metavar="REGION", help="regions (default: every region of the saved models)")
            r.add_argument("--config", metavar="JSON", help=f"settings file whose tier2 and seed are used (default: configs/{name}.json)")
            r.add_argument("--out", metavar="PATH", help="where to save the new models (default: overwrite --model)")
            utils.add_save_forecasts(r)
            group.append(r)
        for q in group:
            q.add_argument("--model", default=str(out_dir(name) / SAVED_MODEL[name]), metavar="PATH",
                           help=f"saved model file (default: results/{RESULTS[name]}/{SAVED_MODEL[name]})")
            q.add_argument("--device", default="auto" if name == "tft" else "cpu",
                           help="cpu, cuda, mps, ... (default: " + ("cuda if available, else cpu)" if name == "tft" else "cpu; the networks are small)"))
    s = p.parse_args(argv)
    utils.check_dates(p, s)
    return s

def main(argv=None):
    s = parse_settings(argv)
    {"baseline": run_baseline, "weather": run_weather, "tft": run_tft, "carboncast": run_carboncast}[s.model_name](s)

if __name__ == "__main__":
    main()
