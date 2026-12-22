# Race strategy from real F1 lap data

[Open the interactive dashboard](https://harshsinha-labs.github.io/f1-race-strategy-analysis/dashboard/) · [View operational readiness](OPERATIONAL_READINESS.md)

**Portfolio scope:** This is a reproducible offline research/demo project. Its operational deployment gate remains **NO-GO**; the project-specific reasons and evidence limits are documented below and in `OPERATIONAL_READINESS.md`.

This case study uses historical F1 race laps and tyre stints from the [OpenF1 API](https://openf1.org/docs/). OpenF1 documents historical data from 2023 onward as free to access without authentication. The default example is 2024 Bahrain; the tracked [2026 Qatar pre-race result snapshot](reports/race_strategy_2026_qatar.md) accompanies the multi-season analysis.

## Run

Python 3.10+ is recommended. In this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python race_strategy.py
```

Default case: 2024 Bahrain Grand Prix, driver number 1. To select another race/driver, use `python race_strategy.py --target Monza --driver 16`. Run `python race_strategy.py --help` for options. First run downloads and caches historical race data; subsequent runs use the local cache. `--refresh` downloads it again.

For the pre-race version, run `python prospective_strategy.py --year 2026 --target Qatar --driver 1 --race-laps 58`. It uses the latest practice session, earlier race history, and an explicitly supplied scheduled race distance. It does not use the target race's completed lap-time profile to construct the strategy estimate. The original `race_strategy.py` remains a retrospective counterfactual for comparison.

## Data, method, and validation

The script downloads race sessions, laps, tyre stints, optional pit-lap records, and driver names. When an older endpoint is unavailable, pit laps are inferred from stint boundaries and that limitation is logged. It joins each lap to the recorded tyre compound and age, removes pit-in and pit-out laps and non-dry compounds, and normalizes lap time against the field median for the same race lap. A Random Forest predicts relative lap pace using driver, compound, tyre age, and race progress. The prospective model reports an expanding-window walk-forward score that trains only on earlier sessions. API gaps and availability are recorded in `outputs/data_availability_<year>.json`; free-tier requests are paced, and incomplete downloads are retried on the next run.

## Default case results

For Max Verstappen in the 2024 Bahrain GP, the held-out Random Forest MAE is 0.577 s, slightly worse than the 0.566 s driver/compound mean baseline. Across 5-fold race-grouped validation, the Random Forest MAE is 0.797 s versus 0.794 s for the baseline. This remains the retrospective default example and does not show a useful improvement over the simple baseline.

The pre-race 2026 Qatar experiment uses 2023–2026 history and selects **Medium → Hard**, one stop after lap 19, at an assumed 22-second pit loss. Its expanding-window backtest covers 79 races and 79,784 clean laps: lap-time MAE is **3.389 s** versus **3.390 s** for the practice-calibrated baseline, and the Random Forest beats that baseline on 42 of 79 races. This 0.001 s difference is negligible. The race-level MAE p90 is 7.46 s; the top two strategy plans differ by only 0.58 s. The one-stop vs two-stop gap is 15.50 s, but those strategy totals still inherit the large forecast uncertainty. Pit-loss changes from 18 to 26 seconds did not change the leading plan. The gate remains **NO-GO**. The tracked [result snapshot](reports/race_strategy_2026_qatar.md) and [validation metrics](reports/race_strategy_2023_2026_validation.json) are in the repository; running the script recreates local artifacts under `outputs/`.

For strategy enumeration, predicted relative pace is added to the target race's observed field-median pace for each lap. One-stop and two-stop compound sequences and pit windows are compared under an explicit 22-second pit-loss-per-stop assumption. Tyre stint lengths are capped at the 95th percentile observed in the training races to avoid unsupported extrapolation. You can change pit loss with `--pit-loss`.

The Qatar leading plan remained the same at pit-loss assumptions of 18, 22, and 26 seconds per stop. The first/second strategy gap is 0.58 seconds, far below the historical race-level error, so this sensitivity check does not establish a dependable strategy ranking.

## Important interpretation

The original script remains a **retrospective counterfactual**: its lap-by-lap field pace comes from the completed race. The prospective script derives its target pace profile from practice and earlier races, with an expanding-window backtest. Practice-to-race conversion remains uncertain, and its 3.389 s lap MAE is too large for precise strategy calls. Neither script models traffic, position, overtaking, changing safety-car timing, undercuts, fuel separately, warm-up, or driver adaptation. Pit loss is an assumption because total pit-lane time is not the same as time lost versus staying on track. These portfolio models do not establish the strategy a team should have chosen.

The historical API responses are cached in `.cache/`; processed laps are saved in `data/processed/race_laps_2024.csv`. Generated charts, metrics, predictions, and the written case-study report are in `outputs/`.
