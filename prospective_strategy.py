"""Pre-race F1 pace and strategy experiment using practice data and prior races.

Unlike race_strategy.py's historical counterfactual, this script never uses a
target race's completed lap-time profile to build its forecast. It uses the last
practice session before the race, calibration learned from earlier race/practice
pairs, and race-profile shapes learned from earlier races only.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

import race_strategy as base

OUT = base.OUT
DATA = base.DATA
DRY = base.DRY_COMPOUNDS


def download_practice(year: int, races: pd.DataFrame, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    processed = DATA / f"practice_laps_{year}.csv"
    if processed.exists() and not refresh:
        frame = pd.read_csv(processed)
        required_columns = {"year", "race_session_key", "practice_session_key", "driver_number",
                            "lap_number", "compound", "tyre_age", "lap_time_s"}
        availability_path = OUT / f"practice_availability_{year}.json"
        if required_columns.issubset(frame.columns) and availability_path.exists():
            return frame, json.loads(availability_path.read_text(encoding="utf-8"))
        print(f"Rebuilding {processed.name}: cached schema or availability metadata is incomplete.", flush=True)

    sessions = base.get_json("sessions", {"year": year}, f"{year}_all_sessions", refresh)
    practice_sessions = []
    race_by_meeting = races.drop_duplicates("meeting_key").set_index("meeting_key")
    missing = []
    for meeting_key, race in race_by_meeting.iterrows():
        candidates = [s for s in sessions if int(s.get("meeting_key", -1)) == int(meeting_key)
                      and "practice" in str(s.get("session_name", "")).lower()]
        race_start = pd.to_datetime(race.get("session_date"), utc=True, errors="coerce")
        if pd.isna(race_start):
            race_start = pd.to_datetime(race.get("date_start"), utc=True, errors="coerce")
        candidates = [s for s in candidates if pd.to_datetime(s.get("date_start"), utc=True, errors="coerce") < race_start]
        if not candidates:
            missing.append({"meeting_key": int(meeting_key), "location": race.get("location"), "reason": "no earlier practice session listed"})
            continue
        selected = max(candidates, key=lambda s: str(s.get("date_start", "")))
        practice_sessions.append((race, selected))

    rows = []
    for race, session in practice_sessions:
        session_key = int(session["session_key"])
        meeting_key = int(session["meeting_key"])
        label = str(race.get("location", meeting_key))
        print(f"Loading pre-race {session.get('session_name')} for {label}...", flush=True)
        prefix = f"{year}_{meeting_key}_{session_key}_practice"
        try:
            laps = pd.DataFrame(base.get_json("laps", {"session_key": session_key}, f"{prefix}_laps", refresh))
            stints = pd.DataFrame(base.get_json("stints", {"session_key": session_key}, f"{prefix}_stints", refresh))
        except Exception as exc:
            missing.append({"meeting_key": meeting_key, "location": label, "session_key": session_key, "reason": str(exc)})
            continue
        if laps.empty or stints.empty:
            missing.append({"meeting_key": meeting_key, "location": label, "session_key": session_key, "reason": "empty practice laps or stints"})
            continue

        tyre_rows = []
        for stint in stints.to_dict("records"):
            if pd.isna(stint.get("lap_start")) or pd.isna(stint.get("lap_end")):
                continue
            compound = str(stint.get("compound", "")).upper()
            if compound not in DRY:
                continue
            start, end = int(stint["lap_start"]), int(stint["lap_end"])
            age_start = float(stint.get("tyre_age_at_start") or 0)
            for lap in range(start, end + 1):
                tyre_rows.append({"driver_number": str(stint["driver_number"]), "lap_number": lap,
                                  "compound": compound, "tyre_age": age_start + lap - start})
        if not tyre_rows:
            missing.append({"meeting_key": meeting_key, "location": label, "session_key": session_key, "reason": "no dry-tyre stint metadata"})
            continue
        laps["driver_number"] = laps.driver_number.astype(str)
        laps["lap_number"] = pd.to_numeric(laps.lap_number, errors="coerce")
        laps["lap_time_s"] = pd.to_numeric(laps.lap_duration, errors="coerce")
        laps["is_pit_out_lap"] = laps.is_pit_out_lap.fillna(False).astype(bool)
        laps = laps.merge(pd.DataFrame(tyre_rows), on=["driver_number", "lap_number"], how="inner")
        laps = laps[~laps.is_pit_out_lap & laps.lap_time_s.between(45, 180) & laps.tyre_age.between(0, 65)].copy()
        if laps.empty:
            missing.append({"meeting_key": meeting_key, "location": label, "session_key": session_key, "reason": "no clean dry practice laps"})
            continue
        laps["year"] = year
        laps["race_session_key"] = int(race.session_key)
        laps["meeting_key"] = meeting_key
        laps["practice_session_key"] = session_key
        laps["practice_name"] = session.get("session_name", "Practice")
        laps["location"] = label
        rows.append(laps[["year", "race_session_key", "meeting_key", "practice_session_key", "practice_name",
                          "location", "driver_number", "lap_number", "compound", "tyre_age", "lap_time_s"]])

    if not rows:
        raise RuntimeError(f"No usable practice lap data was available for {year}.")
    practice = pd.concat(rows, ignore_index=True)
    practice.to_csv(processed, index=False)
    availability = {"year": year, "races_with_practice": int(practice.race_session_key.nunique()),
                    "race_sessions_with_usable_laps": int(races.session_key.nunique()),
                    "missing_practice": missing}
    (OUT / f"practice_availability_{year}.json").write_text(json.dumps(availability, indent=2), encoding="utf-8")
    return practice, availability


def robust_practice_summary(practice: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    # Use each driver's best clean lap on each compound, then the field median
    # of drivers' best laps. Long-run medians are too fuel/traffic dependent to
    # serve as the event's absolute lap-time scale.
    settled = practice[practice.tyre_age >= 1]
    if settled.empty:
        settled = practice
    summary = settled.groupby(["race_session_key", "driver_number", "compound"], as_index=False).agg(
        practice_reference_s=("lap_time_s", "min"), practice_laps=("lap_time_s", "size"))
    driver_best = summary.groupby(["race_session_key", "driver_number"]).practice_reference_s.min().rename("driver_best_s")
    event_medians = driver_best.groupby("race_session_key").median().rename("event_practice_reference_s")
    summary = summary.join(event_medians, on="race_session_key")
    summary["practice_relative_pct"] = (summary.practice_reference_s / summary.event_practice_reference_s - 1) * 100
    return summary, float(event_medians.median())


def available_practice_compounds(year: int, meeting_key: int, race_session_key: int,
                                refresh: bool = False) -> list[str]:
    """Use any pre-race practice stint to identify dry compounds, never race results."""
    sessions = base.get_json("sessions", {"year": year}, f"{year}_all_sessions", refresh)
    race = next((s for s in sessions if int(s.get("session_key", -1)) == race_session_key), None)
    if not race:
        return []
    race_start = pd.to_datetime(race.get("date_start"), utc=True, errors="coerce")
    compounds = set()
    candidates = [s for s in sessions if int(s.get("meeting_key", -1)) == meeting_key
                  and "practice" in str(s.get("session_name", "")).lower()
                  and pd.to_datetime(s.get("date_start"), utc=True, errors="coerce") < race_start]
    for session in candidates:
        key = int(session["session_key"])
        prefix = f"{year}_{meeting_key}_{key}_practice"
        try:
            stints = base.get_json("stints", {"session_key": key}, f"{prefix}_stints", refresh)
        except Exception:
            continue
        compounds.update(str(row.get("compound", "")).upper() for row in stints)
    return sorted(compounds & DRY)


def fit_context(prior: pd.DataFrame, prior_practice: pd.DataFrame) -> dict:
    practice_summary, _ = robust_practice_summary(prior_practice)
    race_pair = prior.groupby(["session_key", "driver_number", "compound"], as_index=False).relative_pace_pct.median()
    pairs = practice_summary.merge(race_pair, left_on=["race_session_key", "driver_number", "compound"],
                                   right_on=["session_key", "driver_number", "compound"], how="inner")

    # Learn how practice pace offsets historically map to race pace offsets.
    if len(pairs) >= 12 and pairs.practice_relative_pct.std() > 1e-6:
        slope, intercept = np.polyfit(pairs.practice_relative_pct, pairs.relative_pace_pct, 1)
        slope = float(np.clip(slope, 0.0, 2.0))
        intercept = float(np.median(pairs.relative_pace_pct - slope * pairs.practice_relative_pct))
    else:
        slope, intercept = 0.5, 0.0

    ratios = []
    shape_rows = []
    for session_key, event in prior.groupby("session_key"):
        event_practice = prior_practice[prior_practice.race_session_key == session_key]
        if event_practice.empty:
            continue
        _, practice_median = robust_practice_summary(event_practice)
        race_profile = event.groupby("lap_number").field_median_s.median().dropna()
        if not len(race_profile) or not np.isfinite(practice_median) or practice_median <= 0:
            continue
        race_median = float(race_profile.median())
        ratios.append(race_median / practice_median)
        distance = float(event.race_laps.max())
        for lap_number, field_time in race_profile.items():
            bin_id = min(19, max(0, int((float(lap_number) / distance) * 20)))
            shape_rows.append({"bin": bin_id, "pace_ratio": float(field_time) / race_median})
    if not ratios:
        raise RuntimeError("Could not learn a practice-to-race pace conversion from prior events.")
    shape = pd.DataFrame(shape_rows).groupby("bin").pace_ratio.median()
    shape = shape.reindex(range(20)).interpolate(limit_direction="both").fillna(1.0).to_numpy()
    return {"pair_table": race_pair.groupby(["driver_number", "compound"]).relative_pace_pct.median(),
            "driver_table": prior.groupby("driver_number").relative_pace_pct.median(),
            "global_relative": float(prior.relative_pace_pct.median()),
            "practice_to_race_slope": slope, "practice_to_race_intercept": intercept,
            "practice_race_pairs": int(len(pairs)), "pace_scale": float(np.median(ratios)),
            "pace_scale_samples": len(ratios), "profile_shape": shape,
            "stint_age_cap": prior.groupby("compound").tyre_age.quantile(.95).floordiv(1).to_dict()}


def practice_corrections(practice_target: pd.DataFrame, context: dict) -> dict:
    summary, _ = robust_practice_summary(practice_target)
    if summary.empty:
        return {}
    summary = summary[summary.race_session_key == practice_target.race_session_key.iloc[0]]
    corrections = {}
    pair = context["pair_table"]
    drivers = context["driver_table"]
    for row in summary.itertuples():
        key = (str(row.driver_number), str(row.compound))
        prior_rel = pair.get(key, drivers.get(str(row.driver_number), context["global_relative"]))
        expected_race_rel = context["practice_to_race_intercept"] + context["practice_to_race_slope"] * row.practice_relative_pct
        corrections[key] = float(expected_race_rel - prior_rel)
    return corrections


def relative_predictions(model, rows: pd.DataFrame, context: dict, corrections: dict) -> np.ndarray:
    predicted = model.predict(rows[base.NUMERIC + base.CATEGORICAL])
    adjustment = np.array([corrections.get((str(d), str(c)), 0.0)
                           for d, c in zip(rows.driver_number, rows.compound)])
    return predicted + adjustment


def forward_evaluation(season: pd.DataFrame, practice: pd.DataFrame, minimum_train_races: int = 5):
    order = season[["session_key", "session_date"]].drop_duplicates().sort_values(["session_date", "session_key"])
    sessions = order.session_key.astype(int).tolist()
    predictions = []
    race_metrics = []
    for i in range(minimum_train_races, len(sessions)):
        target_key = sessions[i]
        target_event = season.loc[season.session_key == target_key, ["location", "session_date"]].iloc[0]
        print(f"Walk-forward race {i + 1}/{len(sessions)}: {target_event.location} ({target_event.session_date}); training on {i} earlier races...", flush=True)
        prior_keys = set(sessions[:i])
        prior = season[season.session_key.isin(prior_keys)]
        target = season[season.session_key == target_key].copy()
        target_practice = practice[practice.race_session_key == target_key]
        prior_practice = practice[practice.race_session_key.isin(prior_keys)]
        if target_practice.empty or prior_practice.race_session_key.nunique() < 3:
            continue
        context = fit_context(prior, prior_practice)
        model = base.make_model(seed=700 + i)
        model.fit(prior[base.NUMERIC + base.CATEGORICAL], prior.relative_pace_pct)
        corrections = practice_corrections(target_practice, context)
        _, practice_median = robust_practice_summary(target_practice)
        predicted_race_median = practice_median * context["pace_scale"]
        bins = np.minimum(19, np.maximum(0, (target.lap_number / target.race_laps * 20).astype(int)))
        field_profile = predicted_race_median * context["profile_shape"][bins.to_numpy()]
        target["prospective_field_profile_s"] = field_profile
        target["prospective_pred_relative_pct"] = relative_predictions(model, target, context, corrections)
        target["prospective_baseline_relative_pct"] = [
            corrections.get((str(d), str(c)), context["pair_table"].get((str(d), str(c)),
                               context["driver_table"].get(str(d), context["global_relative"])))
            for d, c in zip(target.driver_number, target.compound)]
        target["prospective_pred_lap_time_s"] = field_profile * (1 + target.prospective_pred_relative_pct / 100)
        target["prospective_baseline_lap_time_s"] = field_profile * (1 + target.prospective_baseline_relative_pct / 100)
        target["prospective_training_races"] = i
        target["practice_session_key"] = int(target_practice.practice_session_key.iloc[0])
        predictions.append(target)
        race_metrics.append({"session_key": target_key, "location": str(target.location.iloc[0]),
                             "train_races": i, "practice_session_key": int(target_practice.practice_session_key.iloc[0]),
                             "lap_count": int(len(target)),
                             "model_mae_s": float(mean_absolute_error(target.lap_time_s, target.prospective_pred_lap_time_s)),
                             "practice_calibrated_baseline_mae_s": float(mean_absolute_error(target.lap_time_s, target.prospective_baseline_lap_time_s)),
                             "practice_reference_s": practice_median, "predicted_race_median_s": predicted_race_median})
    if not predictions:
        raise RuntimeError("No forward validation races had enough earlier practice/race data.")
    frame = pd.concat(predictions, ignore_index=True)
    metrics = {"method": "expanding-window; target features from practice and prior races only",
               "first_5_races_for_training": minimum_train_races,
               "evaluated_races": len(race_metrics), "clean_laps": int(len(frame)),
               "absolute_lap_time_mae_s": float(mean_absolute_error(frame.lap_time_s, frame.prospective_pred_lap_time_s)),
               "practice_calibrated_baseline_mae_s": float(mean_absolute_error(frame.lap_time_s, frame.prospective_baseline_lap_time_s)),
               "absolute_lap_time_rmse_s": float(np.sqrt(mean_squared_error(frame.lap_time_s, frame.prospective_pred_lap_time_s))),
               "race_level_mae_median_s": float(np.median([r["model_mae_s"] for r in race_metrics])),
               "race_level_mae_p90_s": float(np.quantile([r["model_mae_s"] for r in race_metrics], .9)),
               "random_forest_beats_baseline_races": int(sum(r["model_mae_s"] < r["practice_calibrated_baseline_mae_s"] for r in race_metrics)),
               "race_level_results": race_metrics}
    return frame, metrics


def scenario_rankings(prior: pd.DataFrame, practice_target: pd.DataFrame, model, context: dict,
                      driver: str, race_laps: int, pit_loss: float,
                      available_compounds: list[str] | None = None):
    target_session = int(practice_target.race_session_key.iloc[0])
    driver = str(driver)
    event = practice_target
    if not len(event[event.driver_number == driver]):
        raise ValueError(f"Driver {driver} has no usable pre-race practice laps.")
    compounds = sorted((set(event.compound.astype(str)) | set(available_compounds or [])) & DRY)
    if len(compounds) < 2:
        raise RuntimeError(f"Practice data has fewer than two dry compounds: {compounds}.")
    correction = practice_corrections(event, context)
    _, practice_median = robust_practice_summary(event)
    scale = context["pace_scale"]
    field_profile = practice_median * scale * context["profile_shape"][np.minimum(19, (np.arange(1, race_laps + 1) / race_laps * 20).astype(int))]
    min_stint = max(8, min(12, race_laps // 4))
    scenarios = []
    for stops in (1, 2):
        stint_count = stops + 1
        for sequence in itertools.product(compounds, repeat=stint_count):
            if any(sequence[k] == sequence[k + 1] for k in range(stops)):
                continue
            if stops == 1:
                pit_options = ((lap,) for lap in range(min_stint, race_laps - min_stint + 1))
            else:
                pit_options = ((a, b) for a in range(min_stint, race_laps - 2 * min_stint + 1)
                               for b in range(a + min_stint, race_laps - min_stint + 1))
            for pits in pit_options:
                ends = (*pits, race_laps)
                starts = (1, *(p + 1 for p in pits))
                lengths = [end - start + 1 for start, end in zip(starts, ends)]
                if any(length < min_stint for length in lengths):
                    continue
                if any(length - 1 > context["stint_age_cap"].get(compound, 0)
                       for compound, length in zip(sequence, lengths)):
                    continue
                rows = []
                for compound, start, length in zip(sequence, starts, lengths):
                    for lap in range(start, start + length):
                        rows.append({"driver_number": driver, "compound": compound,
                                     "tyre_age": float(lap - start), "lap_number": float(lap),
                                     "lap_fraction": lap / race_laps})
                scenarios.append((sequence, pits, pd.DataFrame(rows)))
    feature_rows = pd.concat([s[2] for s in scenarios], ignore_index=True)
    rel = relative_predictions(model, feature_rows, context, correction).reshape(len(scenarios), race_laps) / 100
    output = []
    for (sequence, pits, _), pace_offsets in zip(scenarios, rel):
        time_s = float(np.sum(field_profile * (1 + pace_offsets)) + len(pits) * pit_loss)
        output.append({"stops": len(pits), "first_compound": sequence[0], "second_compound": sequence[1],
                       "third_compound": sequence[2] if len(sequence) > 2 else "",
                       "pit_lap_1": pits[0], "pit_lap_2": pits[1] if len(pits) > 1 else np.nan,
                       "predicted_total_s": time_s, "pit_loss_s_per_stop": pit_loss,
                       "pace_basis": "practice-derived scale × prior-race profile"})
    return pd.DataFrame(output).sort_values("predicted_total_s").reset_index(drop=True), practice_median, scale, compounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--history-start-year", type=int, default=2023,
                        help="first historical season to include for training and forward validation")
    parser.add_argument("--target", default="Qatar")
    parser.add_argument("--driver", default="1")
    parser.add_argument("--pit-loss", type=float, default=22.0)
    parser.add_argument("--race-laps", type=int, default=None,
                        help="Scheduled race distance; if omitted, uses the target event's observed lap count for retrospective backtesting only")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    if args.history_start_year > args.year:
        parser.error("--history-start-year must be less than or equal to --year")
    history_years = list(range(args.history_start_year, args.year + 1))
    season_parts, practice_parts, availability_by_year = [], [], {}
    for history_year in history_years:
        print(f"Preparing historical F1 data for {history_year}...", flush=True)
        year_season = base.download_season(history_year, refresh=args.refresh)
        year_practice, year_availability = download_practice(history_year, year_season, args.refresh)
        year_season["driver_number"] = year_season.driver_number.astype(str)
        year_season["compound"] = year_season.compound.astype(str).str.upper()
        year_practice["driver_number"] = year_practice.driver_number.astype(str)
        year_practice["compound"] = year_practice.compound.astype(str).str.upper()
        season_parts.append(year_season)
        practice_parts.append(year_practice)
        availability_by_year[str(history_year)] = year_availability
    season = pd.concat(season_parts, ignore_index=True)
    practice = pd.concat(practice_parts, ignore_index=True)
    season["driver_number"] = season.driver_number.astype(str)
    season["compound"] = season.compound.astype(str).str.upper()
    event_rows = season[["year", "session_key", "meeting_key", "location", "session_date", "race_laps"]].drop_duplicates()
    target_rows = event_rows[(event_rows.year == args.year)
                             & event_rows.location.str.contains(args.target, case=False, na=False)]
    if target_rows.session_key.nunique() != 1:
        raise SystemExit(f"Target {args.target!r} did not resolve to one available race.")
    target_key = int(target_rows.session_key.iloc[0])
    target_info = target_rows.iloc[0]
    target_race = season[season.session_key == target_key]
    race_laps = args.race_laps if args.race_laps is not None else int(target_race.race_laps.max())
    target_practice = practice[practice.race_session_key == target_key]
    if target_practice.empty:
        raise SystemExit(f"No pre-race practice data available for {args.target}.")

    forward, validation = forward_evaluation(season, practice)
    validation["history_seasons"] = history_years
    forward.to_csv(OUT / "prospective_walk_forward_predictions.csv", index=False)
    (OUT / f"prospective_validation_{args.year}.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    target_availability = availability_by_year[str(args.year)]
    availability = {
        "history_start_year": args.history_start_year,
        "target_year": args.year,
        "races_with_practice": sum(int(v.get("races_with_practice", 0)) for v in availability_by_year.values()),
        "race_sessions_with_usable_laps": sum(int(v.get("race_sessions_with_usable_laps", 0)) for v in availability_by_year.values()),
        "target_year_availability": target_availability,
        "availability_by_year": availability_by_year,
    }
    prior = season[season.session_date < target_info.session_date]
    prior_practice = practice[practice.race_session_key.isin(prior.session_key)]
    if prior.session_key.nunique() < 5 or prior_practice.race_session_key.nunique() < 3:
        raise SystemExit("Target race does not have enough earlier race and practice data.")
    context = fit_context(prior, prior_practice)
    model = base.make_model(seed=42)
    model.fit(prior[base.NUMERIC + base.CATEGORICAL], prior.relative_pace_pct)
    compounds_before_race = available_practice_compounds(args.year, int(target_info.meeting_key), target_key, args.refresh)
    ranking, practice_median, pace_scale, compounds = scenario_rankings(
        prior, target_practice, model, context, args.driver, race_laps, args.pit_loss, compounds_before_race)

    # Pit-loss uncertainty changes one-stop versus two-stop trade-offs directly.
    # Re-rank each fixed pace prediction at a small, explicit loss range.
    nominal_plan = ranking.iloc[0]
    pit_loss_sensitivity = []
    for candidate_loss in (max(0.0, args.pit_loss - 4.0), args.pit_loss,
                           args.pit_loss + 4.0):
        adjusted = ranking.predicted_total_s - ranking.stops * args.pit_loss + ranking.stops * candidate_loss
        winner_idx = adjusted.idxmin()
        winner = ranking.loc[winner_idx]
        pit_loss_sensitivity.append({
            "pit_loss_s_per_stop": candidate_loss,
            "winning_stops": int(winner.stops),
            "winning_compounds": [winner.first_compound, winner.second_compound]
                + ([winner.third_compound] if winner.stops == 2 else []),
            "pit_lap_1": int(winner.pit_lap_1),
            "pit_lap_2": None if pd.isna(winner.pit_lap_2) else int(winner.pit_lap_2),
            "predicted_total_s": float(adjusted.loc[winner_idx]),
            "nominal_top_plan_stays_best": bool(winner_idx == nominal_plan.name),
        })

    ranking.to_csv(OUT / "prospective_strategy_rankings.csv", index=False)
    availability["target_race"] = str(target_info.location)
    availability["target_practice_session_key"] = int(target_practice.practice_session_key.iloc[0])
    best = ranking.iloc[0]
    summary = {"year": args.year, "history_seasons": history_years,
               "target_race": str(target_info.location), "target_session_key": target_key,
               "target_practice_session_key": int(target_practice.practice_session_key.iloc[0]),
               "target_driver_number": str(args.driver), "race_laps": race_laps,
               "dry_compounds_seen_before_race": compounds,
               "practice_reference_s": practice_median, "learned_practice_to_race_scale": pace_scale,
               "pace_scale_samples_from_prior_races": context["pace_scale_samples"],
               "practice_race_calibration_pairs": context["practice_race_pairs"],
               "pit_loss_s_per_stop": args.pit_loss, "strategy_scenarios": len(ranking),
               "pit_loss_sensitivity": pit_loss_sensitivity,
               "best_strategy": {k: (None if pd.isna(v) else (v.item() if isinstance(v, np.generic) else v))
                                 for k, v in best.to_dict().items()}, "forward_validation": validation,
               "practice_availability": availability,
               "limitations": ["Practice session pace is affected by fuel, setup, traffic, and tire preparation.",
                               "Race pace scale and lap-profile shape are estimated from prior events only.",
                               "The backtest uses recorded completed lap count as the scheduled-distance proxy; a shortened race needs its planned lap count supplied separately.",
                               "The backtest scores observed lap states after the fact; the scenario ranking itself uses practice and earlier races only.",
                               "Traffic, safety-car timing, weather changes, tire warm-up, and car-specific engineering inputs are not modeled."]}
    best_by_stops = ranking.loc[ranking.groupby("stops").predicted_total_s.idxmin()].set_index("stops")
    one_stop = best_by_stops.loc[1]
    two_stop = best_by_stops.loc[2]
    stop_margin = abs(float(one_stop.predicted_total_s) - float(two_stop.predicted_total_s))
    summary["strategy_comparison"] = {
        "best_one_stop_s": float(one_stop.predicted_total_s),
        "best_two_stop_s": float(two_stop.predicted_total_s),
        "one_vs_two_stop_gap_s": stop_margin,
        "first_vs_second_plan_gap_s": float(ranking.iloc[1].predicted_total_s - ranking.iloc[0].predicted_total_s),
        "ranking_is_robust": False,
    }
    no_go_reasons = []
    if validation["evaluated_races"] < 30:
        no_go_reasons.append("fewer than 30 forward-held-out races")
    if validation["absolute_lap_time_mae_s"] > 1.0:
        no_go_reasons.append("lap-time MAE exceeds 1.0 second operational gate")
    if validation["absolute_lap_time_mae_s"] >= validation["practice_calibrated_baseline_mae_s"]:
        no_go_reasons.append("model does not beat the practice-calibrated baseline")
    if stop_margin <= validation["race_level_mae_p90_s"]:
        no_go_reasons.append("best one-stop/two-stop gap is below historical race-level error p90")
    if summary["strategy_comparison"]["first_vs_second_plan_gap_s"] <= validation["race_level_mae_p90_s"]:
        no_go_reasons.append("top-ranked plan gap is below historical race-level error p90")
    no_go_reasons.append("traffic, weather, safety-car timing, and team telemetry are not modeled")
    summary["operational_gate"] = {"status": "NO_GO", "decision_support_allowed": False,
                                   "reasons": no_go_reasons}
    (OUT / "prospective_evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    report = f"""# Prospective race strategy experiment: {args.year} {target_info.location}

## Pre-race strategy estimate

For driver #{args.driver}, the top-ranked plan using the latest practice session and earlier race history is **{best.first_compound.title()} → {best.second_compound.title()}{(' → ' + best.third_compound.title()) if best.stops == 2 else ''}**, with {int(best.stops)} stop(s), pitting after lap(s) {int(best.pit_lap_1)}{(' and ' + str(int(best.pit_lap_2))) if best.stops == 2 else ''}. Estimated time: {best.predicted_total_s:.1f}s using {args.pit_loss:.1f}s assumed loss per stop. This is an experimental model output, not a team recommendation.

The target race's completed lap times and field-median profile are not used to create this ranking. The expected field pace scale comes from the median of each driver's best clean lap in the target's latest pre-race practice session, multiplied by a practice-to-race factor learned from earlier events. The lap-by-lap profile shape, relative-pace model, and practice-to-race correction are also fitted using earlier events from seasons {args.history_start_year}–{args.year} only. Race distance is {race_laps} laps; {'it was explicitly supplied with --race-laps' if args.race_laps is not None else 'the default backtest uses the completed event lap count; supply --race-laps for a strictly pre-race deployment'}.

The best one-stop estimate is {one_stop.predicted_total_s:.1f}s and the best two-stop estimate is {two_stop.predicted_total_s:.1f}s, a modeled gap of {stop_margin:.1f}s. The second-ranked plan is only {ranking.iloc[1].predicted_total_s - ranking.iloc[0].predicted_total_s:.2f}s behind the first. Those small ranking gaps are not robust given the lap-level forecast error.

Pit-loss sensitivity re-ranks the same pace forecasts at {max(0.0, args.pit_loss - 4.0):.0f}s, {args.pit_loss:.0f}s, and {args.pit_loss + 4.0:.0f}s per stop. This exposes whether the selected plan depends on the assumed pit-loss value; it does not account for uncertainty in tire degradation, traffic, weather, or the lap-time model.

## Forward validation

Across {validation['evaluated_races']} later races and {validation['clean_laps']:,} clean laps, absolute lap-time MAE was **{validation['absolute_lap_time_mae_s']:.2f}s** versus **{validation['practice_calibrated_baseline_mae_s']:.2f}s** for the practice-calibrated driver/compound baseline. Model race-level MAE median was {validation['race_level_mae_median_s']:.2f}s and 90th percentile {validation['race_level_mae_p90_s']:.2f}s. The Random Forest beat the baseline in {validation['random_forest_beats_baseline_races']} of {validation['evaluated_races']} held-out races.

This expanding-window evaluation constructs each held-out race forecast using only earlier race sessions and that event's practice data. The target race contributes only the observed lap-time labels used to calculate the score, not the forecast inputs.

## Data coverage and limits

The configured history window spans {args.history_start_year}–{args.year}. Race sessions with usable lap data and sessions with usable pre-race practice are:

| Season | Race sessions | Sessions with usable practice |
|---|---:|---:|
{''.join(f"| {year} | {availability['availability_by_year'][str(year)]['race_sessions_with_usable_laps']} | {availability['availability_by_year'][str(year)]['races_with_practice']} |\n" for year in history_years)}

The {args.year} data snapshot contains {availability['target_year_availability']['race_sessions_with_usable_laps']} usable race sessions and practice for {availability['target_year_availability']['races_with_practice']} races; missing endpoints and unfinished sessions are recorded in `data_availability_{args.year}.json`. Per-year practice gaps are listed in `practice_availability_<year>.json`.

## Operational gate: NO-GO

This prototype is not cleared to recommend a live race strategy. The recorded gate reasons are: {', '.join(no_go_reasons)}. Use the ranking only as an offline research comparison.

Practice pace may not match race pace because fuel, setup, traffic, and tire preparation differ. The scale conversion is learned from prior events. The backtest uses recorded completed lap count as a proxy for scheduled distance; a shortened race needs its planned lap count supplied separately. Traffic, safety-car timing, dynamic weather, tire warm-up, live position, and team telemetry are not modeled. The 2026 forecast was built from pre-race practice and earlier races; further prospective seasons and target-team calibration are required before operational use.

## Reproduce

From this folder run `python -m pip install -r requirements.txt`, then `python prospective_strategy.py --year {args.year} --history-start-year {args.history_start_year} --target {args.target} --driver {args.driver} --race-laps {race_laps}`. OpenF1 historical session, lap, stint, and pit records are cached under `.cache/`; new requests are paced for the free API limit.
"""
    (OUT / "prospective_analysis_report.md").write_text(report, encoding="utf-8")
    print(f"Forward validation: model MAE {validation['absolute_lap_time_mae_s']:.2f}s; baseline {validation['practice_calibrated_baseline_mae_s']:.2f}s")
    print(f"{validation['evaluated_races']} races / {validation['clean_laps']:,} laps; target practice sessions available for {availability['races_with_practice']} races")
    print(f"Best pre-race plan for #{args.driver}: {best.first_compound} -> {best.second_compound}, {int(best.stops)} stop(s), after lap {int(best.pit_lap_1)}; {best.predicted_total_s:.1f}s")
    print(f"Report and outputs saved under {OUT}")


if __name__ == "__main__":
    main()
