# Prospective race strategy experiment: 2026 Qatar

## Pre-race strategy estimate

For driver #1, the top-ranked plan using the latest practice session and earlier race history is **Medium → Hard**, with 1 stop(s), pitting after lap(s) 19. Estimated time: 5133.9s using 22.0s assumed loss per stop. This is an experimental model output, not a team recommendation.

The target race's completed lap times and field-median profile are not used to create this ranking. The expected field pace scale comes from the median of each driver's best clean lap in the target's latest pre-race practice session, multiplied by a practice-to-race factor learned from earlier events. The lap-by-lap profile shape, relative-pace model, and practice-to-race correction are also fitted using earlier events from seasons 2023–2026 only. Race distance is 58 laps; it was explicitly supplied with --race-laps.

The best one-stop estimate is 5133.9s and the best two-stop estimate is 5149.4s, a modeled gap of 15.5s. The second-ranked plan is only 0.58s behind the first. Those small ranking gaps are not robust given the lap-level forecast error.

Pit-loss sensitivity re-ranks the same pace forecasts at 18s, 22s, and 26s per stop. This exposes whether the selected plan depends on the assumed pit-loss value; it does not account for uncertainty in tire degradation, traffic, weather, or the lap-time model.

## Forward validation

Across 79 later races and 79,784 clean laps, absolute lap-time MAE was **3.39s** versus **3.39s** for the practice-calibrated driver/compound baseline. Model race-level MAE median was 2.98s and 90th percentile 7.46s. The Random Forest beat the baseline in 42 of 79 held-out races.

This expanding-window evaluation constructs each held-out race forecast using only earlier race sessions and that event's practice data. The target race contributes only the observed lap-time labels used to calculate the score, not the forecast inputs.

## Data coverage and limits

The configured history spans 2023–2026. Race sessions with usable lap data and sessions with usable pre-race practice were:

| Season | Race sessions with usable laps | Races with usable practice |
|---|---:|---:|
| 2023 | 22 | 18 |
| 2024 | 23 | 20 |
| 2025 | 24 | 24 |
| 2026 | 22 | 22 |

Across the four seasons, 91 race sessions had usable lap data and 84 had usable practice. For 2026, two listed sessions lacked lap endpoint records and the season-closing Abu Dhabi session had not finished when this data snapshot was retrieved. Per-season API gaps are documented in `data_availability_<year>.json` and `practice_availability_<year>.json`.

## Operational gate: NO-GO

This prototype is not cleared to recommend a live race strategy. The recorded gate reasons are: lap-time MAE exceeds 1.0 second operational gate, top-ranked plan gap is below historical race-level error p90, traffic, weather, safety-car timing, and team telemetry are not modeled. Use the ranking only as an offline research comparison.

Practice pace may not match race pace because fuel, setup, traffic, and tire preparation differ. The backtest uses recorded completed lap count as a proxy for scheduled distance; a shortened race needs its planned lap count supplied separately. The model omits traffic, safety-car timing, dynamic weather, tire warm-up, live position, and team telemetry. The Qatar estimate used practice and earlier races only, but further prospective seasons and target-team calibration are required before operational use.

## Reproduce

From this folder run `python -m pip install -r requirements.txt`, then `python prospective_strategy.py --year 2026 --history-start-year 2023 --target Qatar --driver 1 --race-laps 58`. OpenF1 historical session, lap, stint, and pit records are cached under `.cache/`; new requests are paced for the free API limit.
