"""Race strategy case study using real 2024 F1 timing and tyre data from OpenF1."""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
BASE = "https://api.openf1.org/v1"
RAW = ROOT / ".cache"
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
for folder in (RAW, DATA, OUT):
    folder.mkdir(parents=True, exist_ok=True)

NUMERIC = ["tyre_age", "lap_number", "lap_fraction"]
CATEGORICAL = ["driver_number", "compound"]
DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}


def get_json(endpoint: str, params: dict, cache_name: str, refresh: bool = False):
    """Fetch a public historical OpenF1 endpoint and cache the response locally."""
    cache_file = RAW / f"{cache_name}.json.gz"
    if cache_file.exists() and not refresh:
        with gzip.open(cache_file, "rt", encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(5):
        response = requests.get(f"{BASE}/{endpoint}", params=params, timeout=90)
        if response.status_code != 429 or attempt == 4:
            break
        retry_after = response.headers.get("Retry-After")
        delay = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
        print(f"  API rate limited; retrying in {delay:.0f}s...", flush=True)
        time.sleep(delay)
    response.raise_for_status()
    payload = response.json()
    with gzip.open(cache_file, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    # The OpenF1 community tier is capped at 30 requests/minute. Stay just
    # below that limit so multi-season downloads do not depend on long 429 waits.
    time.sleep(2.05)
    return payload


def download_season(year: int, refresh: bool = False) -> pd.DataFrame:
    processed_file = DATA / f"race_laps_{year}.csv"
    availability_file = OUT / f"data_availability_{year}.json"
    if processed_file.exists() and not refresh:
        cached = pd.read_csv(processed_file)
        required_columns = {"year", "session_key", "session_date", "meeting_key",
                            "driver_number", "relative_pace_pct"}
        # If earlier collection was interrupted by rate limits, use existing
        # endpoint caches and retry only the missing requests on the next run.
        schema_current = required_columns.issubset(cached.columns)
        if availability_file.exists() and schema_current:
            prior = json.loads(availability_file.read_text(encoding="utf-8"))
            if not any("429" in str(row.get("reason", "")) for row in prior.get("unavailable_sessions", [])):
                return cached
        elif schema_current:
            return cached
        else:
            print(f"Rebuilding {processed_file.name}: cached schema is missing required columns.", flush=True)

    sessions = get_json("sessions", {"year": year, "session_name": "Race"}, f"{year}_sessions", refresh)
    if not sessions:
        raise RuntimeError(f"OpenF1 returned no race sessions for {year}.")
    races = []
    unavailable = []
    for session in sessions:
        session_key = int(session["session_key"])
        meeting_key = int(session["meeting_key"])
        location = session.get("country_name") or session.get("location") or str(meeting_key)
        prefix = f"{year}_{meeting_key}_{session_key}"
        session_end = pd.to_datetime(session.get("date_end"), utc=True, errors="coerce")
        if not pd.isna(session_end) and session_end.to_pydatetime() > datetime.now(timezone.utc):
            unavailable.append({"session_key": session_key, "location": location, "reason": "session has not finished yet"})
            continue
        print(f"Loading {year} {location} race data...", flush=True)
        try:
            laps = pd.DataFrame(get_json("laps", {"session_key": session_key}, f"{prefix}_laps", refresh))
            stints = pd.DataFrame(get_json("stints", {"session_key": session_key}, f"{prefix}_stints", refresh))
        except requests.HTTPError as exc:
            unavailable.append({"session_key": session_key, "location": location,
                                "reason": f"required laps/stints endpoint unavailable: {exc}"})
            print(f"  Skipping: required laps/stints data unavailable ({exc.response.status_code}, {exc.response.url}).", flush=True)
            continue
        # Pit-lap telemetry is useful but optional in historical sessions. If
        # absent, infer the pit-in lap from non-final stint boundaries below.
        try:
            pits = pd.DataFrame(get_json("pit", {"session_key": session_key}, f"{prefix}_pit", refresh))
        except requests.HTTPError as exc:
            pits = pd.DataFrame()
            unavailable.append({"session_key": session_key, "location": location,
                                "reason": f"optional pit endpoint unavailable; using stint boundary: {exc}"})
            print(f"  Pit endpoint unavailable ({exc.response.status_code}); deriving pit-in laps from stints.", flush=True)
        if laps.empty or stints.empty:
            print(f"  Skipping: lap or tyre stint endpoint returned no rows.", flush=True)
            unavailable.append({"session_key": session_key, "location": location, "reason": "empty laps or stints endpoint"})
            continue

        race_laps = int(pd.to_numeric(laps["lap_number"], errors="coerce").max())
        laps = laps.rename(columns={"lap_duration": "lap_time_s", "lap_number": "lap_number"})
        laps["lap_number"] = pd.to_numeric(laps["lap_number"], errors="coerce")
        laps["lap_time_s"] = pd.to_numeric(laps["lap_time_s"], errors="coerce")
        laps["driver_number"] = laps["driver_number"].astype(str)
        stints["driver_number"] = stints["driver_number"].astype(str)

        # Expand stints to their constituent laps; tyre age starts at the API's recorded age.
        tyre_rows = []
        for stint in stints.to_dict("records"):
            if pd.isna(stint.get("lap_start")) or pd.isna(stint.get("lap_end")):
                continue
            compound = str(stint.get("compound", "")).upper()
            if compound not in DRY_COMPOUNDS:
                continue
            start, end = int(stint["lap_start"]), int(stint["lap_end"])
            age_start = float(stint.get("tyre_age_at_start") or 0)
            for lap_no in range(start, end + 1):
                tyre_rows.append({"driver_number": str(stint["driver_number"]), "lap_number": lap_no,
                                  "compound": compound, "tyre_age": age_start + lap_no - start})
        tyres = pd.DataFrame(tyre_rows)
        if tyres.empty:
            continue
        laps = laps.merge(tyres, on=["driver_number", "lap_number"], how="inner")

        # Remove pit entry/out laps, which include non-racing time and distort tyre pace.
        if not pits.empty and {"driver_number", "lap_number"}.issubset(pits.columns):
            pit_keys = set(zip(pits.driver_number.astype(str), pd.to_numeric(pits.lap_number, errors="coerce").fillna(-1).astype(int)))
            laps["pit_in_lap"] = [(d, int(l)) in pit_keys for d, l in zip(laps.driver_number, laps.lap_number)]
        else:
            pit_keys = set()
            for _, driver_stints in stints.groupby("driver_number", sort=False):
                driver_stints = driver_stints.sort_values("stint_number")
                for row in driver_stints.iloc[:-1].itertuples():
                    if pd.notna(row.lap_end):
                        pit_keys.add((str(row.driver_number), int(row.lap_end)))
            laps["pit_in_lap"] = [(d, int(l)) in pit_keys for d, l in zip(laps.driver_number, laps.lap_number)]
        laps["is_pit_out_lap"] = laps.get("is_pit_out_lap", False).fillna(False).astype(bool)
        laps = laps[~laps.pit_in_lap & ~laps.is_pit_out_lap].copy()
        laps = laps[laps.lap_time_s.between(45, 180) & laps.tyre_age.between(0, 65)]
        if laps.empty:
            unavailable.append({"session_key": session_key, "location": location, "reason": "no usable dry clean laps"})
            continue

        # Normalize for circuit length and shared lap-by-lap conditions. The strategy
        # simulation later restores target-race field pace for each lap.
        lap_base = laps.groupby("lap_number").lap_time_s.median().rename("field_median_s")
        laps = laps.join(lap_base, on="lap_number")
        laps["relative_pace_pct"] = (laps.lap_time_s / laps.field_median_s - 1.0) * 100.0
        laps["lap_fraction"] = laps.lap_number / max(float(laps.lap_number.max()), 1.0)
        laps["session_key"] = session_key
        laps["meeting_key"] = meeting_key
        laps["session_date"] = str(session.get("date_start") or session.get("date_end") or "")[:10]
        laps["location"] = location
        laps["year"] = year
        # Keep event race distance consistent even when a driver retires early.
        laps["race_laps"] = race_laps
        races.append(laps[["year", "session_key", "session_date", "meeting_key", "location", "driver_number", "lap_number",
                           "race_laps", "compound", "tyre_age", "lap_time_s", "field_median_s", "relative_pace_pct", "lap_fraction"]])

    if not races:
        raise RuntimeError(f"No usable dry-tyre race laps were returned for {year}.")
    season = pd.concat(races, ignore_index=True)
    season.to_csv(processed_file, index=False)
    availability_file.write_text(json.dumps({
        "year": year,
        "sessions_listed": len(sessions),
        "sessions_with_usable_laps": int(season.session_key.nunique()),
        "unavailable_sessions": unavailable,
    }, indent=2), encoding="utf-8")
    return season


def make_model(seed=42):
    transform = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=2), CATEGORICAL),
        ("numeric", "passthrough", NUMERIC),
    ])
    model = RandomForestRegressor(n_estimators=350, min_samples_leaf=5, max_features=.85,
                                  random_state=seed, n_jobs=-1)
    return make_pipeline(transform, model)


def grouped_cross_validation(season: pd.DataFrame, folds: int = 5):
    """Score complete unseen races, never splitting laps from one race across folds."""
    splitter = GroupKFold(n_splits=folds)
    pieces = []
    X, y, groups = season[NUMERIC + CATEGORICAL], season.relative_pace_pct, season.session_key
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        train, test = season.iloc[train_idx], season.iloc[test_idx].copy()
        model = make_model(seed=100 + fold)
        model.fit(train[NUMERIC + CATEGORICAL], train.relative_pace_pct)
        test["cv_pred_relative_pct"] = model.predict(test[NUMERIC + CATEGORICAL])
        pair_mean = train.groupby(["driver_number", "compound"]).relative_pace_pct.mean()
        driver_mean = train.groupby("driver_number").relative_pace_pct.mean()
        global_mean = float(train.relative_pace_pct.median())
        test["cv_baseline_relative_pct"] = [pair_mean.get((d, c), driver_mean.get(d, global_mean))
                                             for d, c in zip(test.driver_number, test.compound)]
        test["cv_pred_lap_time_s"] = test.field_median_s * (1 + test.cv_pred_relative_pct / 100)
        test["cv_baseline_lap_time_s"] = test.field_median_s * (1 + test.cv_baseline_relative_pct / 100)
        test["cv_fold"] = fold
        pieces.append(test)
    predictions = pd.concat(pieces, ignore_index=True)
    summary = {
        "method": f"{folds}-fold GroupKFold by race session",
        "races": int(predictions.session_key.nunique()),
        "clean_laps": int(len(predictions)),
        "random_forest_mae_s": float(mean_absolute_error(predictions.lap_time_s, predictions.cv_pred_lap_time_s)),
        "driver_compound_baseline_mae_s": float(mean_absolute_error(predictions.lap_time_s, predictions.cv_baseline_lap_time_s)),
        "random_forest_rmse_s": float(np.sqrt(mean_squared_error(predictions.lap_time_s, predictions.cv_pred_lap_time_s))),
    }
    return predictions, summary


def walk_forward_validation(season: pd.DataFrame, min_train_races: int = 5):
    """Evaluate each race using only earlier races from the same season.

    The target is relative pace (percentage from that race/lap's field median),
    so this is a retrospective driver-pace comparison. It does not claim an
    absolute pre-race lap-time forecast: the target race's field median is only
    used to define the evaluation target, never as a model feature.
    """
    session_order = season[["session_key"] + (["session_date"] if "session_date" in season else [])].drop_duplicates()
    if "session_date" in session_order and session_order.session_date.fillna("").astype(str).str.len().gt(0).all():
        session_order = session_order.sort_values(["session_date", "session_key"])
    else:
        session_order = session_order.sort_values("session_key")
    sessions = session_order.session_key.dropna().astype(int).tolist()
    if len(sessions) <= min_train_races:
        raise RuntimeError(f"Walk-forward evaluation needs more than {min_train_races} races; found {len(sessions)}.")
    pieces = []
    for fold, session in enumerate(sessions[min_train_races:], start=1):
        train = season[season.session_key.astype(int).isin(sessions[:min_train_races + fold - 1])]
        test = season[season.session_key.astype(int) == session].copy()
        if train.empty or test.empty:
            continue
        model = make_model(seed=500 + fold)
        model.fit(train[NUMERIC + CATEGORICAL], train.relative_pace_pct)
        test["wf_pred_relative_pct"] = model.predict(test[NUMERIC + CATEGORICAL])
        pair_mean = train.groupby(["driver_number", "compound"]).relative_pace_pct.mean()
        driver_mean = train.groupby("driver_number").relative_pace_pct.mean()
        global_mean = float(train.relative_pace_pct.median())
        test["wf_baseline_relative_pct"] = [pair_mean.get((d, c), driver_mean.get(d, global_mean))
                                               for d, c in zip(test.driver_number, test.compound)]
        test["wf_train_races"] = int(train.session_key.nunique())
        test["wf_fold"] = fold
        pieces.append(test)
    if not pieces:
        raise RuntimeError("No race predictions were produced by walk-forward validation.")
    predictions = pd.concat(pieces, ignore_index=True)
    summary = {
        "method": f"expanding-window walk-forward; first {min_train_races} races used for training",
        "training_races_initial": min_train_races,
        "evaluated_races": int(predictions.session_key.nunique()),
        "clean_laps": int(len(predictions)),
        "random_forest_mae_relative_pct": float(mean_absolute_error(predictions.relative_pace_pct, predictions.wf_pred_relative_pct)),
        "driver_compound_baseline_mae_relative_pct": float(mean_absolute_error(predictions.relative_pace_pct, predictions.wf_baseline_relative_pct)),
        "random_forest_rmse_relative_pct": float(np.sqrt(mean_squared_error(predictions.relative_pace_pct, predictions.wf_pred_relative_pct))),
        "first_test_session_key": int(predictions.session_key.min()),
        "last_test_session_key": int(predictions.session_key.max()),
    }
    summary["random_forest_mae_improvement_pct"] = float(
        100 * (summary["driver_compound_baseline_mae_relative_pct"] - summary["random_forest_mae_relative_pct"])
        / summary["driver_compound_baseline_mae_relative_pct"]
    ) if summary["driver_compound_baseline_mae_relative_pct"] else 0.0
    return predictions, summary


def evaluate_holdout(season: pd.DataFrame, target_session: int):
    train = season[season.session_key != target_session]
    test = season[season.session_key == target_session].copy()
    if len(train) < 500 or len(test) < 100:
        raise RuntimeError(f"Not enough clean laps to evaluate the held-out race (train={len(train)}, test={len(test)}).")
    model = make_model()
    model.fit(train[NUMERIC + CATEGORICAL], train.relative_pace_pct)
    test["pred_relative_pct"] = model.predict(test[NUMERIC + CATEGORICAL])
    test["pred_lap_time_s"] = test.field_median_s * (1 + test.pred_relative_pct / 100)

    # Simple transparent benchmark: average relative pace for that driver and compound
    # in other races, falling back to the training-set median for unseen combinations.
    pair_mean = train.groupby(["driver_number", "compound"]).relative_pace_pct.mean()
    driver_mean = train.groupby("driver_number").relative_pace_pct.mean()
    test["baseline_relative_pct"] = [pair_mean.get((d, c), driver_mean.get(d, train.relative_pace_pct.median()))
                                     for d, c in zip(test.driver_number, test.compound)]
    test["baseline_lap_time_s"] = test.field_median_s * (1 + test.baseline_relative_pct / 100)
    metrics = {
        "training_races": int(train.session_key.nunique()),
        "training_clean_laps": int(len(train)),
        "heldout_clean_laps": int(len(test)),
        "random_forest_mae_s": float(mean_absolute_error(test.lap_time_s, test.pred_lap_time_s)),
        "driver_compound_baseline_mae_s": float(mean_absolute_error(test.lap_time_s, test.baseline_lap_time_s)),
        "random_forest_rmse_s": float(np.sqrt(mean_squared_error(test.lap_time_s, test.pred_lap_time_s))),
    }
    return model, test, metrics


def simulate(season: pd.DataFrame, test: pd.DataFrame, model, target_session: int,
             driver_number: str, pit_loss_override: float | None = None):
    race = season[season.session_key == target_session].copy()
    driver = race[race.driver_number == str(driver_number)]
    if driver.empty:
        available = sorted(race.driver_number.unique(), key=lambda x: int(x))
        raise ValueError(f"Driver number {driver_number} has no clean laps in target race. Available: {available}")
    race_laps = int(race.race_laps.max())
    # Use the recorded field median as the lap-by-lap track/neutralization profile.
    profile = race.groupby("lap_number").field_median_s.median().reindex(range(1, race_laps + 1))
    profile = profile.interpolate(limit_direction="both")
    compounds = sorted(set(race.compound) & DRY_COMPOUNDS)
    pit_loss = float(pit_loss_override) if pit_loss_override is not None else 22.0
    if pit_loss_override is None:
        # Documented, explicit default because total pit-lane time is not pit loss.
        # OpenF1 pit data reports lane duration, which includes pit service and is not
        # directly comparable with the racing line; use a transparent 22 s assumption.
        pit_loss = 22.0
    min_stint = max(8, min(12, race_laps // 4))
    max_stop = race_laps - min_stint
    if len(compounds) < 2:
        raise RuntimeError(f"Need two dry compounds in target race; found {compounds}.")

    # Don't let the optimizer extrapolate the tyre-age model beyond the middle 95%
    # of what it observed in training races.
    training = season[season.session_key != target_session]
    age_caps = training.groupby("compound").tyre_age.quantile(.95).floordiv(1).to_dict()
    actual = driver.sort_values("lap_number")
    starting_compound = str(actual.iloc[0].compound)
    starting_age = float(actual.iloc[0].tyre_age)

    scenarios = []
    for stops in (1, 2):
        stint_count = stops + 1
        for sequence in itertools.product(compounds, repeat=stint_count):
            if any(sequence[i] == sequence[i + 1] for i in range(stops)):
                continue
            if stops == 1:
                pit_tuples = ((p,) for p in range(min_stint, race_laps - min_stint + 1))
            else:
                pit_tuples = ((p1, p2) for p1 in range(min_stint, race_laps - 2 * min_stint + 1)
                              for p2 in range(p1 + min_stint, race_laps - min_stint + 1))
            for pit_tuple in pit_tuples:
                stint_ends = (*pit_tuple, race_laps)
                stint_starts = (1, *(p + 1 for p in pit_tuple))
                lengths = [end - start + 1 for start, end in zip(stint_starts, stint_ends)]
                if any(length < min_stint for length in lengths):
                    continue
                ages_at_start = [starting_age if i == 0 and sequence[i] == starting_compound else 0.0
                                 for i in range(stint_count)]
                if any(ages_at_start[i] + lengths[i] - 1 > age_caps.get(sequence[i], 0)
                       for i in range(stint_count)):
                    continue
                rows = []
                for i, (compound, start, length, age_start) in enumerate(zip(sequence, stint_starts, lengths, ages_at_start)):
                    for lap in range(start, start + length):
                        rows.append({"driver_number": str(driver_number), "compound": compound,
                                     "tyre_age": float(age_start + lap - start), "lap_number": float(lap),
                                     "lap_fraction": lap / race_laps})
                scenarios.append((sequence, pit_tuple, pd.DataFrame(rows)))
    if not scenarios:
        raise RuntimeError("No one- or two-stop scenarios fit within the training-data tyre-age ranges.")
    # All strategies cover every lap; predict in one batch and then score each plan.
    features = pd.concat([scenario[2] for scenario in scenarios], ignore_index=True)
    relative = model.predict(features[NUMERIC + CATEGORICAL]).reshape(len(scenarios), race_laps) / 100.0
    plans = []
    for (sequence, pit_tuple, _), rel in zip(scenarios, relative):
        plans.append({"driver_number": str(driver_number), "stops": len(pit_tuple),
                      "first_compound": sequence[0], "second_compound": sequence[1],
                      "third_compound": sequence[2] if len(sequence) > 2 else "",
                      "pit_lap_1": pit_tuple[0], "pit_lap_2": pit_tuple[1] if len(pit_tuple) > 1 else np.nan,
                      "predicted_total_s": float((profile.to_numpy() * (1.0 + rel)).sum() + len(pit_tuple) * pit_loss),
                      "assumed_pit_loss_s": pit_loss})
    
    rankings = pd.DataFrame(plans).sort_values("predicted_total_s").reset_index(drop=True)
    actual_compounds = actual[["compound", "lap_number", "tyre_age"]].sort_values("lap_number")
    actual_compounds = actual_compounds[(actual_compounds.compound != actual_compounds.compound.shift()) |
                                        (actual_compounds.tyre_age < actual_compounds.tyre_age.shift())]
    actual_compounds = actual_compounds.rename(columns={"lap_number": "stint_start_lap", "tyre_age": "starting_tyre_age"}).reset_index(drop=True)
    return rankings, actual_compounds, race_laps, float(actual.lap_time_s.sum()), compounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--target", default="Bahrain", help="Substring of the target race location (default: Bahrain)")
    parser.add_argument("--driver", default="1", help="OpenF1 driver number (2024 default: 1)")
    parser.add_argument("--pit-loss", type=float, default=None, help="Pit loss assumption in seconds (default: 22)")
    parser.add_argument("--refresh", action="store_true", help="Redownload cached endpoints and rebuild processed data")
    args = parser.parse_args()

    season = download_season(args.year, refresh=args.refresh)
    season["driver_number"] = season.driver_number.astype(str)
    season["compound"] = season.compound.astype(str).str.upper()
    target = season[season.location.str.contains(args.target, case=False, na=False)]
    if target.empty:
        raise SystemExit(f"No race matching {args.target!r} in {args.year} data.")
    # Location matching is checked by distinct event, then exactly one meeting is required.
    event = target[["session_key", "meeting_key", "location", "race_laps"]].drop_duplicates()
    if event.session_key.nunique() != 1:
        choices = ", ".join(sorted(event.location.unique()))
        raise SystemExit(f"Target {args.target!r} is ambiguous. Matching races: {choices}")
    target_session = int(event.session_key.iloc[0])
    location = str(event.location.iloc[0])
    cv_predictions, cv_metrics = grouped_cross_validation(season)
    wf_predictions, wf_metrics = walk_forward_validation(season)
    model, heldout, metrics = evaluate_holdout(season, target_session)
    driver_arg = str(args.driver)
    rankings, actual_stints, distance, actual_clean_total, compounds = simulate(
        season, heldout, model, target_session, driver_arg, args.pit_loss)

    driver_name = driver_arg
    try:
        driver_payload = get_json("drivers", {"session_key": target_session}, f"{target_session}_drivers", args.refresh)
        d = next((x for x in driver_payload if str(x.get("driver_number")) == driver_arg), None)
        if d:
            driver_name = d.get("full_name") or d.get("broadcast_name") or driver_arg
    except requests.RequestException:
        pass
    raw_stints = pd.DataFrame(get_json("stints", {"session_key": target_session}, f"{target_session}_observed_stints", args.refresh))
    if not raw_stints.empty:
        actual_stints = raw_stints[raw_stints.driver_number.astype(str) == driver_arg].copy()
        actual_stints = actual_stints.sort_values("stint_number")
        actual_stints["pit_after_lap"] = pd.to_numeric(actual_stints.lap_start, errors="coerce") - 1
        if not actual_stints.empty:
            actual_stints.loc[actual_stints.index[0], "pit_after_lap"] = np.nan
        actual_stints = actual_stints[["stint_number", "compound", "lap_start", "lap_end",
                                       "tyre_age_at_start", "pit_after_lap"]]
    metrics.update({"year": args.year, "target_race": location, "target_session_key": target_session,
                    "target_driver_number": driver_arg, "target_driver_name": driver_name,
                    "race_distance_laps": distance, "compounds_used": compounds,
                    "strategy_pit_loss_assumption_s": float(args.pit_loss if args.pit_loss is not None else 22.0)})
    metrics["grouped_cross_validation"] = cv_metrics
    metrics["walk_forward_validation"] = wf_metrics
    availability_file = OUT / f"data_availability_{args.year}.json"
    if availability_file.exists():
        metrics["data_availability"] = json.loads(availability_file.read_text(encoding="utf-8"))

    rankings.to_csv(OUT / "strategy_rankings.csv", index=False)
    heldout.to_csv(OUT / "heldout_lap_predictions.csv", index=False)
    cv_predictions.to_csv(OUT / "grouped_cv_predictions.csv", index=False)
    wf_predictions.to_csv(OUT / "walk_forward_predictions.csv", index=False)
    actual_stints.to_csv(OUT / "observed_driver_stints.csv", index=False)
    (OUT / "model_evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    top = rankings.head(12).sort_values("predicted_total_s")
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = []
    for r in top.itertuples():
        route = f"{r.first_compound.title()} → {r.second_compound.title()}"
        if int(r.stops) == 2:
            route += f" → {r.third_compound.title()}"
            stop_laps = f"laps {int(r.pit_lap_1)} & {int(r.pit_lap_2)}"
        else:
            stop_laps = f"lap {int(r.pit_lap_1)}"
        labels.append(f"{route} (after {stop_laps})")
    ax.barh(labels, top.predicted_total_s - rankings.predicted_total_s.min(), color="#e10600")
    ax.set_xlabel("Seconds slower than the model's fastest one- or two-stop plan")
    ax.set_title(f"{args.year} {location}: strategy ranking for {driver_name}\n"
                 f"Historical race pace profile; assumed pit loss {metrics['strategy_pit_loss_assumption_s']:.1f}s")
    ax.invert_yaxis(); fig.tight_layout(); fig.savefig(OUT / "strategy_rankings.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["Random Forest", "Driver + compound mean"]
    values = [cv_metrics["random_forest_mae_s"], cv_metrics["driver_compound_baseline_mae_s"]]
    bars = ax.bar(labels, values, color=["#e10600", "#555555"])
    ax.set_ylabel("Lap-time MAE (s; lower is better)")
    ax.set_title(f"{cv_metrics['races']}-race grouped cross-validation")
    ax.bar_label(bars, fmt="%.3f s", padding=3); ax.set_ylim(0, max(values) * 1.2)
    fig.tight_layout(); fig.savefig(OUT / "validation_comparison.png", dpi=170); plt.close(fig)

    best = rankings.iloc[0]
    best_by_stops = rankings.loc[rankings.groupby("stops").predicted_total_s.idxmin()].sort_values("stops")
    pit_sensitivity_rows = []
    current_pit_loss = float(args.pit_loss if args.pit_loss is not None else 22.0)
    for pit_loss in (5, 10, 15, 20, 22, 25, 30):
        adjusted = rankings.assign(sensitivity_time_s=rankings.predicted_total_s - rankings.stops * current_pit_loss + rankings.stops * pit_loss)
        winner = adjusted.loc[adjusted.sensitivity_time_s.idxmin()]
        pit_sensitivity_rows.append({"pit_loss_per_stop_s": pit_loss, "best_stops": int(winner.stops),
                                     "first_compound": winner.first_compound,
                                     "second_compound": winner.second_compound,
                                     "third_compound": winner.third_compound,
                                     "pit_lap_1": winner.pit_lap_1, "pit_lap_2": winner.pit_lap_2,
                                     "predicted_total_s": float(winner.sensitivity_time_s)})
    pit_sensitivity = pd.DataFrame(pit_sensitivity_rows)
    pit_sensitivity.to_csv(OUT / "pit_loss_sensitivity.csv", index=False)
    one_stop = best_by_stops[best_by_stops.stops == 1].iloc[0]
    two_stop = best_by_stops[best_by_stops.stops == 2].iloc[0]
    best_one_stop_base = one_stop.predicted_total_s - current_pit_loss
    best_two_stop_base = two_stop.predicted_total_s - 2 * current_pit_loss
    break_even_pit_loss = best_one_stop_base - best_two_stop_base

    fig, ax = plt.subplots(figsize=(8, 4))
    for stops in (1, 2):
        base_time = float(best_by_stops.loc[best_by_stops.stops == stops, "predicted_total_s"].iloc[0]) - stops * current_pit_loss
        ax.plot(pit_sensitivity.pit_loss_per_stop_s,
                base_time + stops * pit_sensitivity.pit_loss_per_stop_s,
                marker="o", label=f"{stops}-stop best")
    ax.set_xlabel("Assumed pit loss per stop (s)"); ax.set_ylabel("Best modeled total (s)")
    ax.set_title("Pit-loss sensitivity of the best strategy by stop count"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "pit_loss_sensitivity.png", dpi=170); plt.close(fig)

    report = f"""# Race strategy case study: {args.year} {location}

## Result

For **{driver_name} (#{driver_arg})**, the model's fastest simulated plan is **{best.first_compound.title()} → {best.second_compound.title()}{(' → ' + best.third_compound.title()) if best.stops == 2 else ''}**, with {int(best.stops)} stop(s). Pit after lap(s) {int(best.pit_lap_1)}{(' and ' + str(int(best.pit_lap_2))) if best.stops == 2 else ''}. Estimated total: {best.predicted_total_s:.1f} seconds under the assumptions below. This is a retrospective counterfactual, not a prediction made before the race.

The observed tyre-stint sequence was: {" → ".join(f"{row.compound.title()} laps {int(row.lap_start)}–{int(row.lap_end)}" for row in actual_stints.itertuples())}. The simulated plan is compared with that recorded sequence; it is not evidence the team should have chosen differently.

At the selected {current_pit_loss:.0f}s pit-loss assumption, the best one-stop plan is {one_stop.predicted_total_s:.1f}s and the best two-stop plan is {two_stop.predicted_total_s:.1f}s. They are separated by only {abs(one_stop.predicted_total_s - two_stop.predicted_total_s):.1f}s. The model's target-race lap-time MAE is {metrics['random_forest_mae_s']:.3f}s and five-fold grouped MAE is {cv_metrics['random_forest_mae_s']:.3f}s, so that small strategy gap is not a robust finding. The stop-count preference also changes with the assumed pit loss; the break-even value between these two best plans is about {break_even_pit_loss:.1f}s per stop.

## Data and validation

- Source: OpenF1 historical API, {args.year} Grand Prix race laps, tyre stints and driver metadata.
- Usable dry-tyre clean laps: {len(season)} across {season.session_key.nunique()} races; target race {location} was excluded from model training.
- Target held-out laps evaluated: {metrics['heldout_clean_laps']}.
- Random Forest held-out lap-time MAE: {metrics['random_forest_mae_s']:.3f} s; driver/compound mean baseline MAE: {metrics['driver_compound_baseline_mae_s']:.3f} s.
- {cv_metrics['method']} across {cv_metrics['races']} races: Random Forest MAE {cv_metrics['random_forest_mae_s']:.3f} s vs driver/compound mean baseline MAE {cv_metrics['driver_compound_baseline_mae_s']:.3f} s ({cv_metrics['clean_laps']:,} out-of-fold laps).
- Forward-only check: {wf_metrics['method']}; the model's relative-pace MAE is {wf_metrics['random_forest_mae_relative_pct']:.3f} percentage points versus {wf_metrics['driver_compound_baseline_mae_relative_pct']:.3f} for the baseline over {wf_metrics['evaluated_races']} later races ({wf_metrics['clean_laps']:,} laps). Improvement over baseline: {wf_metrics['random_forest_mae_improvement_pct']:.2f}% (positive means better). This metric is relative pace, not absolute forecasted lap time.
- Data coverage: {metrics.get('data_availability', {}).get('sessions_with_usable_laps', season.session_key.nunique())} sessions with usable laps out of {metrics.get('data_availability', {}).get('sessions_listed', season.session_key.nunique())} listed by the API. Missing sessions and API errors are recorded in `data_availability_{args.year}.json`; some listed sessions may be upcoming or not yet published.
- Race distance: {distance} laps; simulated compounds: {', '.join(compounds)}; pit-loss assumption: {metrics['strategy_pit_loss_assumption_s']:.1f} s.
- Actual recorded stint sequence for the target driver is saved in `observed_driver_stints.csv`; pit-loss sensitivity is in `pit_loss_sensitivity.csv`.

## How the comparison works

The model predicts each driver's lap-time offset relative to the field median for that lap. Normalizing within each race makes lap pace comparable across circuit lengths. The simulation adds those predicted offsets to the target race's observed field-median lap profile, then adds a pit-loss assumption per stop. Tire age, compound, race lap, and driver number are model inputs. Stint lengths are capped at the 95th percentile observed in the training races. The held-out event is completely omitted from fitting. The expanding-window validation trains only on earlier race sessions and scores later sessions; its relative-pace target is still defined using the completed test race's field median, so it validates relative driver-pace generalization rather than a true pre-race forecast.

## Limits

This uses the completed target race's field-median pace profile, so it can reflect that event's weather, track evolution and neutralizations. That makes this a retrospective strategy comparison, not a pre-race forecast. The model does not simulate traffic, undercuts, overtaking, safety-car timing changes, tire warm-up, fuel-mass effects separately, damage, driver behavior changes, or the two-compound rule beyond enumerating the dry compounds observed in that race. Pit loss is a configurable 22-second-per-stop assumption; it is not inferred from total pit-lane duration. The Random Forest does not beat the simple baseline in grouped cross-validation, and the scenario gap is small relative to lap-level error. The strategy ranking is exploratory, not a recommendation. Walk-forward validation reduces future-race training leakage, but the remaining race-median normalization means it is not an absolute forecast available before a race.

## Reproduce

From this project folder: `python -m pip install -r requirements.txt`, then `python race_strategy.py --year {args.year} --target {args.target} --driver {driver_arg}`. Historical API responses are cached under `.cache/`; processed race laps are saved under `data/processed/`.
"""
    (OUT / "analysis_report.md").write_text(report, encoding="utf-8")
    print(f"\nHeld-out race: {args.year} {location} ({target_session})")
    print(f"Validation MAE: model {metrics['random_forest_mae_s']:.3f}s; baseline {metrics['driver_compound_baseline_mae_s']:.3f}s")
    print(f"Driver: {driver_name} (#{driver_arg}); race distance: {distance} laps; dry compounds: {', '.join(compounds)}")
    print(f"Observed clean-lap time total (pit laps excluded): {actual_clean_total:.1f}s")
    route = f"{best.first_compound} -> {best.second_compound}"
    if best.stops == 2:
        route += f" -> {best.third_compound}"
    stop_desc = f"after lap {int(best.pit_lap_1)}" + (f" and lap {int(best.pit_lap_2)}" if best.stops == 2 else "")
    print(f"Best simulated scenario ({int(best.stops)} stop(s)): {route}, pit {stop_desc}")
    print(f"Estimated total: {best.predicted_total_s:.1f}s; assumed pit loss: {best.assumed_pit_loss_s:.1f}s")
    print(f"Best 1-stop vs 2-stop margin: {abs(one_stop.predicted_total_s - two_stop.predicted_total_s):.1f}s; pit-loss break-even: {break_even_pit_loss:.1f}s/stop")
    print(f"\nReport and charts saved to {OUT}")


if __name__ == "__main__":
    main()
