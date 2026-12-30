"""End-to-end public-data demo trainer (no F1TV credentials required).

Loads the latest completed Race session from the public OpenF1 API (2026
preferred), caches responses locally in ``.openf1_cache/``, prepares leak-free
features, trains the Ridge baseline and tree-based model on a chronological
split, saves the trained artifact to ``.models/demo_pace_models.joblib``, and
prints actual validation metrics plus a sample undercut/overcut comparison.

Run with:
    python train_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.config import DEFAULT_FUEL_ASSUMPTIONS, DEFAULT_STRATEGY_ASSUMPTIONS, PROJECT_ROOT
from src.modeling import save_trained_models, train_pace_models
from src.openf1_loader import discover_openf1_demo_session
from src.preprocessing import prepare_laps
from src.strategy import StrategyScenarioInput, compare_undercut_overcut

DEFAULT_MODEL_PATH = PROJECT_ROOT / ".models" / "demo_pace_models.joblib"


def run_demo(output_model_path: Path = DEFAULT_MODEL_PATH) -> int:
    print("Discovering latest completed Race session via public OpenF1 API (no auth)...")
    selection, loaded = discover_openf1_demo_session()
    print(f"Selection: {selection.status_message}")
    if loaded is None:
        if selection.preferred_season_reason:
            print(f"2026 detail: {selection.preferred_season_reason}")
        if selection.actionable_hint:
            print(f"Hint: {selection.actionable_hint}")
        return 1

    print(
        f"Loaded session: {loaded.season} {loaded.event_name} — {loaded.session_name} "
        f"(date={loaded.session_date}, drivers={len(loaded.drivers)}, total_laps={loaded.total_laps})"
    )
    print(f"Weather available: {loaded.field_report.weather_available}")
    print(f"Direct fuel telemetry available: {loaded.field_report.fuel_load_available} (estimated only)")

    prepared, summary = prepare_laps(
        loaded.laps,
        weather_data=loaded.weather_data,
        fuel_assumptions=DEFAULT_FUEL_ASSUMPTIONS,
        total_laps=loaded.total_laps,
    )
    print(
        f"Prepared laps: {summary.total_laps} total -> {summary.clean_laps} clean "
        f"(pit_in={summary.pit_in_laps}, pit_out={summary.pit_out_laps}, "
        f"lap1={summary.lap_one_laps}, yellow={summary.yellow_flag_laps}, "
        f"outliers={summary.outlier_laps}, weather_aligned={summary.weather_aligned_laps})"
    )

    models = train_pace_models(prepared, val_fraction=0.25)
    metadata = {
        "source": "OpenF1 (https://api.openf1.org/v1, CC BY-NC-SA 4.0)",
        "season": loaded.season,
        "event_name": loaded.event_name,
        "session_name": loaded.session_name,
        "session_code": loaded.session_code,
        "session_date": loaded.session_date,
        "clean_laps": summary.clean_laps,
        "split_lap_cutoff": models.split_lap_cutoff,
    }
    saved_path = save_trained_models(models, output_model_path, metadata=metadata)
    print(f"Saved trained model artifact to: {saved_path}")

    print(f"\nChronological validation split: train laps <= {int(models.split_lap_cutoff)}, val laps > {int(models.split_lap_cutoff)}")
    print(f"Features: {', '.join(models.feature_columns)}")
    print(
        f"  Baseline ({models.baseline_metrics.model_name}): "
        f"MAE={models.baseline_metrics.mae_sec:.3f}s, "
        f"RMSE={models.baseline_metrics.rmse_sec:.3f}s, "
        f"R2={models.baseline_metrics.r2:.3f} "
        f"(n_train={models.baseline_metrics.n_train}, n_val={models.baseline_metrics.n_val})"
    )
    print(
        f"  Tree     ({models.tree_metrics.model_name}): "
        f"MAE={models.tree_metrics.mae_sec:.3f}s, "
        f"RMSE={models.tree_metrics.rmse_sec:.3f}s, "
        f"R2={models.tree_metrics.r2:.3f} "
        f"(n_train={models.tree_metrics.n_train}, n_val={models.tree_metrics.n_val})"
    )

    # Sample undercut scenario between two drivers with clean laps before the split cutoff
    snap = int(models.split_lap_cutoff) - 8
    eligible = []
    for drv in loaded.drivers:
        sub = prepared[(prepared["Driver"] == drv) & prepared["is_clean_lap"] & (prepared["LapNumber"] <= snap)]
        if not sub.empty:
            eligible.append((drv, sub.iloc[-1]))
        if len(eligible) == 2:
            break

    if len(eligible) == 2:
        (d1, r1), (d2, r2) = eligible
        scenario = StrategyScenarioInput(
            driver=d1,
            opponent=d2,
            current_lap=snap,
            total_laps=loaded.total_laps or snap + 15,
            horizon_laps=DEFAULT_STRATEGY_ASSUMPTIONS.horizon_laps,
            driver_current_compound=str(r1["Compound"]),
            driver_current_tyre_age=float(r1["tyre_age_laps"]),
            driver_last_lap_sec=float(r1["LapTimeSec"]),
            driver_new_compound="HARD",
            opponent_current_compound=str(r2["Compound"]),
            opponent_current_tyre_age=float(r2["tyre_age_laps"]),
            opponent_last_lap_sec=float(r2["LapTimeSec"]),
            opponent_new_compound="HARD",
            initial_gap_sec=-1.5,
            driver_pit_lap=snap + 2,
            opponent_pit_lap=snap + 4,
            track_temp=float(r1["TrackTemp"]) if r1["TrackTemp"] == r1["TrackTemp"] else None,
            air_temp=float(r1["AirTemp"]) if r1["AirTemp"] == r1["AirTemp"] else None,
        )
        res = compare_undercut_overcut(
            models, scenario, DEFAULT_STRATEGY_ASSUMPTIONS, DEFAULT_FUEL_ASSUMPTIONS
        )
        print(f"\nSample Strategy Comparison ({d1} vs {d2}, snapshot L{snap}, initial gap -1.50s):")
        print(f"  {res.scenario_label}")
        print(f"  Final gap: {res.final_gap_sec:+.2f}s (net {res.net_gap_change_sec:+.2f}s, ±{res.uncertainty_band_sec:.2f}s uncertainty)")
        print(f"  Outcome: {res.estimated_outcome}")

    return 0


if __name__ == "__main__":
    sys.exit(run_demo())
