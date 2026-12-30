"""Tests for undercut vs overcut strategy simulation."""

from __future__ import annotations

import pandas as pd

from src.config import FuelAssumptions, StrategyAssumptions
from src.modeling import train_pace_models
from src.preprocessing import prepare_laps
from src.strategy import StrategyScenarioInput, compare_undercut_overcut


def _make_models():
    rows = []
    for driver, offset in (("VER", 0.0), ("LEC", 0.1)):
        for lap in range(1, 25):
            stint = 1 if lap <= 12 else 2
            tyre_age = lap if lap <= 12 else lap - 12
            rows.append(
                {
                    "Driver": driver,
                    "LapNumber": lap,
                    "Stint": stint,
                    "Compound": "SOFT" if stint == 1 else "HARD",
                    "TyreLife": tyre_age,
                    "LapTime": pd.Timedelta(seconds=90.0 + offset + 0.15 * tyre_age),
                    "LapStartTime": pd.Timedelta(seconds=(lap - 1) * 90.0),
                    "PitInTime": pd.NaT,
                    "PitOutTime": pd.NaT,
                    "TrackStatus": "1",
                    "IsAccurate": True,
                    "Position": 1 if driver == "VER" else 2,
                }
            )
    prepared, _ = prepare_laps(pd.DataFrame(rows), weather_data=None, total_laps=50)
    return train_pace_models(prepared, val_fraction=0.25, random_seed=42)


def test_undercut_overcut_comparison_math_and_events() -> None:
    models = _make_models()
    scenario = StrategyScenarioInput(
        driver="VER",
        opponent="LEC",
        current_lap=20,
        total_laps=50,
        horizon_laps=8,
        driver_current_compound="SOFT",
        driver_current_tyre_age=8.0,
        driver_last_lap_sec=91.2,
        driver_new_compound="HARD",
        opponent_current_compound="SOFT",
        opponent_current_tyre_age=8.0,
        opponent_last_lap_sec=91.3,
        opponent_new_compound="HARD",
        initial_gap_sec=1.5,
        driver_pit_lap=22,
        opponent_pit_lap=24,
    )
    assumptions = StrategyAssumptions(
        pit_lane_loss_sec=22.0,
        pit_loss_uncertainty_sec=1.5,
        out_lap_warmup_penalty_sec=1.0,
        dirty_air_penalty_sec=0.0,
        undercut_fresh_tyre_bonus_sec=0.5,
        horizon_laps=8,
    )
    result = compare_undercut_overcut(
        models=models,
        scenario=scenario,
        strategy_assumptions=assumptions,
        fuel_assumptions=FuelAssumptions(),
    )

    assert "Undercut" in result.scenario_label
    assert len(result.comparison) == 8
    assert "PIT IN" in result.driver_schedule["event"].values
    assert "OUT LAP" in result.driver_schedule["event"].values
    assert "PIT IN" in result.opponent_schedule["event"].values
    assert result.uncertainty_band_sec >= assumptions.pit_loss_uncertainty_sec
    assert len(result.caveats) >= 3

    # Verify exact gap sign convention: initial_gap + opp_cum - drv_cum
    last = result.comparison.iloc[-1]
    expected_gap = scenario.initial_gap_sec + last["opponent_cum_sec"] - last["driver_cum_sec"]
    assert abs(float(last["gap_sec"]) - float(expected_gap)) < 1e-9
