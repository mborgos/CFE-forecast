# src/: running the models and adding new ones

## Running a model

Everything runs through `main.py`, from the repository folder:

```bash
python src/main.py baseline                                  # all baseline models
python src/main.py baseline --models xgboost xgboost-weather # some of them
python src/main.py tft train                                 # train, save, score (only trains and saves with --no-evaluate)
python src/main.py tft evaluate                              # score the saved model again (use --model PATH if you want to specify the model for evaluation)
python src/main.py tft forecast DE --at "2026-03-01 00:00"   # one 168 h forecast of the DE region
python src/main.py carboncast train                          # also: evaluate, forecast, retrain-tier2
```

| Model | Command | Settings | Results |
|---|---|---|---|
| naive baselines (last day, 7-day mean) | run with every model | none | in every model's results |
| XGBoost, XGBoost + weather, LightGBM, LightGBM quantile | `baseline [--models ...]` | `configs/baseline.json` | `results/cfe_7day_baseline/` |
| Temporal Fusion Transformer | `tft train / evaluate / forecast` | `configs/tft.json` | `results/cfe_7day_tft/` |
| two-tier CarbonCast | `carboncast train / evaluate / forecast / retrain-tier2` | `configs/carboncast.json` | `results/cfe_7day_carboncast/` |

Options every training run has: `--regions`, `--start`, `--end` (the data period), `--save-forecasts` (every test forecast to a CSV) and `--config FILE` (another settings file, e.g. a copy with one value changed). `baseline` also has `--models` and `--by-region` (error charts of every region). `--models xgboost-weather` needs the GFS weather data (`python src/data_collection.py weather`); regions without it are skipped.

The settings every model shares (forecast horizon, test and validation months, quantiles, the region with detailed charts `SPECIAL_REGION`) are at the top of `utils.py`. A model's hyperparameters are in its `configs/<model>.json`.

## How a run flows

```
main.py run_<model>()
  ├─ loads the settings:  model.Config.load(--config)              -> configs/<model>.json
  ├─ for each region:     utils.load_region(...), utils.make_windows(cfe)
  │                       model code -> forecasts {model name: (forecast, hour ahead) %CFE}
  │                       -> report.RegionResult(starts, history, actual, forecasts, quantiles)
  └─ report.write_report(results, results folder, learned models, ...)
        -> terminal tables, scores_by_day.csv, figures (plots.py)
```

`write_report` scores every model in `forecasts` against the naive baselines, so a new model gets the same tables, CSVs and charts as the others without any reporting code of its own. Its options add what a model needs: `quantile_model` (the model whose quantiles are in `RegionResult.quantiles`: pinball loss and an interval in the example chart), `comparisons` (pairs of models compared directly), `other_results` (results folders of other models to show next to these), `tables` and `figures` (anything model-specific, made by the model's code and by `plots.py`).

There are two kinds of model:
- **Fit and score in one run** (`baseline`): nothing is saved; every run trains again.
- **Train once, use many times** (`tft`, `carboncast`): `train` saves the model to the results folder; `evaluate` and `forecast` load it. The saved file keeps the settings it was trained with.