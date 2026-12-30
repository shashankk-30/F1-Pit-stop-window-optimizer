"""Tests for chronological splitting and pace modeling boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FuelAssumptions
from src.modeling import (
    chronological_lap_split,
    forecast_stint_pace,
    load_trained_models,
    save_trained_models,
    train_pace_models,
)
from src.preprocessing import prepare_laps


def _make_training_session() -> pd.DataFrame:
    rows = []
    for driver, offset in (("VER", 0.0), ("LEC", 0.35)):
        for lap in range(1, 25):
            stint = 1 if lap <= 12 else 2
            tyre_age = lap if lap <= 12 else lap - 12
            compound = "MEDIUM" if stint == 1 else "HARD"
            # Realistic synthetic shape only for unit testing code correctness
            lap_sec = 91.0 + offset + 0.12 * tyre_age - 0.04 * lap
            rows.append(
                {
                    "Driver": driver,
                    "LapNumber": lap,
                    "Stint": stint,
                    "Compound": compound,
                    "TyreLife": tyre_age,
                    "LapTime": pd.Timedelta(seconds=lap_sec),
                    "LapStartTime": pd.Timedelta(seconds=(lap - 1) * 91.0),
                    "PitInTime": pd.NaT,
                    "PitOutTime": pd.NaT,
                    "TrackStatus": "1",
                    "IsAccurate": True,
                    "Position": 1 if driver == "VER" else 2,
                }
            )
    weather = pd.DataFrame(
        {
            "Time": pd.to_timedelta(np.arange(0, 2500, 300), unit="s"),
            "TrackTemp": np.linspace(32.0, 30.0, 9),
            "AirTemp": np.linspace(22.0, 21.0, 9),
        }
    )
    prepared, _ = prepare_laps(pd.DataFrame(rows), weather_data=weather, total_laps=50)
    return prepared


def test_chronological_split_has_no_overlap() -> None:
    df = _make_training_session()
    train_df, val_df, cutoff = chronological_lap_split(df, val_fraction=0.25)
    assert train_df["LapNumber"].max() <= cutoff
    assert val_df["LapNumber"].min() > cutoff
    assert len(train_df) > 0 and len(val_df) > 0


def test_train_and_forecast_stint_pace() -> None:
    df = _make_training_session()
    models = train_pace_models(df, val_fraction=0.25, random_seed=42)
    assert models.baseline_metrics.mae_sec >= 0.0
    assert models.tree_metrics.mae_sec >= 0.0
    assert models.tree_metrics.n_train > 0 and models.tree_metrics.n_val > 0

    forecast = forecast_stint_pace(
        models=models,
        driver="VER",
        start_lap=25,
        horizon_laps=5,
        compound="HARD",
        starting_tyre_age=13.0,
        initial_prev_lap_sec=91.5,
        fuel_assumptions=FuelAssumptions(),
        total_laps=50,
        track_temp=30.0,
        air_temp=21.0,
        use_model="tree",
    )
    assert len(forecast) == 5
    assert forecast["LapNumber"].tolist() == [25, 26, 27, 28, 29]
    assert forecast["predicted_lap_sec"].notna().all()


def test_chronological_split_rejects_too_few_laps() -> None:
    tiny = pd.DataFrame({"LapNumber": [1, 2, 3], "LapTimeSec": [90.0, 90.1, 90.2]})
    with pytest.raises(ValueError, match="at least 4"):
        chronological_lap_split(tiny)


def test_save_and_load_trained_models_round_trip(tmp_path) -> None:
    df = _make_training_session()
    models = train_pace_models(df, val_fraction=0.25, random_seed=42)
    artifact = tmp_path / "demo_models.joblib"
    save_trained_models(models, artifact, metadata={"season": 2026, "event_name": "Test GP"})

    loaded_models, metadata = load_trained_models(artifact)
    assert metadata == {"season": 2026, "event_name": "Test GP"}
    assert loaded_models.feature_columns == models.feature_columns
    assert loaded_models.tree_metrics.mae_sec == models.tree_metrics.mae_sec

    fc_orig = forecast_stint_pace(
        models=models,
        driver="VER",
        start_lap=25,
        horizon_laps=3,
        compound="HARD",
        starting_tyre_age=13.0,
        initial_prev_lap_sec=91.5,
        fuel_assumptions=FuelAssumptions(),
        total_laps=50,
    )
    fc_loaded = forecast_stint_pace(
        models=loaded_models,
        driver="VER",
        start_lap=25,
        horizon_laps=3,
        compound="HARD",
        starting_tyre_age=13.0,
        initial_prev_lap_sec=91.5,
        fuel_assumptions=FuelAssumptions(),
        total_laps=50,
    )
    assert fc_orig["predicted_lap_sec"].tolist() == fc_loaded["predicted_lap_sec"].tolist()
