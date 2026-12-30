"""Tests for lap cleaning, weather alignment, and leak-free features."""

from __future__ import annotations

import pandas as pd

from src.config import FuelAssumptions
from src.preprocessing import align_weather_to_laps, prepare_laps


def _make_sample_laps() -> pd.DataFrame:
    rows = []
    for lap in range(1, 10):
        rows.append(
            {
                "Driver": "VER",
                "LapNumber": lap,
                "Stint": 1 if lap <= 5 else 2,
                "Compound": "SOFT" if lap <= 5 else "MEDIUM",
                "TyreLife": lap if lap <= 5 else lap - 5,
                "LapTime": pd.Timedelta(seconds=90.0 + 0.2 * lap),
                "LapStartTime": pd.Timedelta(seconds=(lap - 1) * 90.0),
                "PitInTime": pd.Timedelta(seconds=lap * 90.0) if lap == 5 else pd.NaT,
                "PitOutTime": pd.Timedelta(seconds=(lap - 1) * 90.0) if lap == 6 else pd.NaT,
                "TrackStatus": "4" if lap == 4 else "1",
                "IsAccurate": lap != 7,
                "Position": 1,
            }
        )
    return pd.DataFrame(rows)


def test_prepare_laps_flags_pit_sc_lap_one_and_inaccurate() -> None:
    laps = _make_sample_laps()
    fuel = FuelAssumptions(starting_fuel_kg=100.0, burn_per_lap_kg=2.0, fuel_time_penalty_sec_per_kg=0.03)
    prepared, summary = prepare_laps(laps, weather_data=None, fuel_assumptions=fuel, total_laps=50)

    assert summary.total_laps == 9
    assert summary.lap_one_laps == 1
    assert summary.pit_in_laps == 1
    assert summary.pit_out_laps == 1
    assert summary.sc_vsc_red_laps == 1
    assert summary.inaccurate_laps == 1
    # Clean laps should be 2, 3, 8, 9
    clean_lap_nums = prepared.loc[prepared["is_clean_lap"], "LapNumber"].tolist()
    assert clean_lap_nums == [2, 3, 8, 9]

    # Estimated fuel check
    lap1_fuel = float(prepared.loc[prepared["LapNumber"] == 1, "estimated_fuel_kg"].iloc[0])
    lap6_fuel = float(prepared.loc[prepared["LapNumber"] == 6, "estimated_fuel_kg"].iloc[0])
    assert lap1_fuel == 100.0
    assert lap6_fuel == 90.0


def test_align_weather_uses_backward_asof_without_future_leak() -> None:
    laps = pd.DataFrame(
        {
            "LapNumber": [1, 2, 3],
            "LapStartTime": pd.to_timedelta([0, 90, 180], unit="s"),
        }
    )
    weather = pd.DataFrame(
        {
            "Time": pd.to_timedelta([0, 100, 200], unit="s"),
            "TrackTemp": [30.0, 35.0, 40.0],
            "AirTemp": [20.0, 22.0, 24.0],
        }
    )
    aligned, count = align_weather_to_laps(laps, weather)
    assert count == 3
    # At t=90s, lap 2 MUST still see 30.0 (not future t=100s value 35.0)
    assert aligned["TrackTemp"].tolist() == [30.0, 30.0, 35.0]


def test_align_weather_filters_zero_track_temp_sensor_dropouts() -> None:
    laps = pd.DataFrame(
        {
            "LapNumber": [1, 2, 3],
            "LapStartTime": pd.to_timedelta([0, 90, 180], unit="s"),
        }
    )
    weather = pd.DataFrame(
        {
            "Time": pd.to_timedelta([0, 100, 200], unit="s"),
            "TrackTemp": [31.5, 0.0, 32.0],
            "AirTemp": [25.0, 25.0, 25.0],
        }
    )
    aligned, count = align_weather_to_laps(laps, weather)
    assert count == 3
    # At t=180s, the bogus 0.0°C dropout at t=100s must NOT propagate; prior valid 31.5°C stays.
    assert aligned["TrackTemp"].tolist() == [31.5, 31.5, 31.5]


def test_lagged_features_do_not_leak_current_lap() -> None:
    laps = _make_sample_laps()
    prepared, _ = prepare_laps(laps, weather_data=None, total_laps=50)
    lap2 = prepared.loc[prepared["LapNumber"] == 2].iloc[0]
    lap3 = prepared.loc[prepared["LapNumber"] == 3].iloc[0]
    # Lap 2 is first clean lap in stint 1, so prev_lap_sec must be NaN
    assert pd.isna(lap2["prev_lap_sec"])
    # Lap 3's prev_lap_sec must equal Lap 2's LapTimeSec
    assert lap3["prev_lap_sec"] == lap2["LapTimeSec"]
