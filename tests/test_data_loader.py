"""Tests for FastF1 session-load error handling and fallback search order."""

from __future__ import annotations

import logging
import sys
import types
from unittest.mock import patch

import pandas as pd
import pytest

from src.data_loader import (
    FastF1LoadError,
    LoadedSession,
    classify_fastf1_error,
    discover_default_demo_session,
    load_session_data,
)


def test_classify_fastf1_error_distinguishes_categories() -> None:
    auth_cat, auth_hint = classify_fastf1_error(
        RuntimeError("Data not loaded"),
        captured_logs=["No F1 account credentials available. Set F1_USERNAME and F1_PASSWORD."],
    )
    assert auth_cat == "auth"
    assert "F1_USERNAME" in auth_hint

    net_cat, net_hint = classify_fastf1_error(
        ConnectionError("Failed to establish a new connection: [Errno 11001] getaddrinfo failed")
    )
    assert net_cat == "network"
    assert "network" in net_hint.lower()
    assert "F1_USERNAME" not in net_hint

    unavail_cat, unavail_hint = classify_fastf1_error(
        RuntimeError("The data you are trying to access has not been loaded yet.")
    )
    assert unavail_cat == "unavailable"
    assert "F1_USERNAME" not in unavail_hint

    unknown_cat, unknown_hint = classify_fastf1_error(ValueError("Unexpected parse failure"))
    assert unknown_cat == "unknown"
    assert "F1_USERNAME" not in unknown_hint


def test_load_session_data_wraps_session_load_network_error() -> None:
    fake_session = types.SimpleNamespace()

    def _boom(**kwargs):
        raise ConnectionError("Read timed out while contacting Ergast API")

    fake_session.load = _boom
    fake_fastf1 = types.SimpleNamespace(
        Cache=types.SimpleNamespace(enable_cache=lambda _path: None),
        get_session=lambda season, event, code: fake_session,
    )

    with patch.dict(sys.modules, {"fastf1": fake_fastf1}):
        with pytest.raises(FastF1LoadError) as exc_info:
            load_session_data(2025, "Abu Dhabi Grand Prix", "R")

    assert exc_info.value.category == "network"
    assert "F1_USERNAME" not in exc_info.value.hint


def test_load_session_data_uses_captured_auth_warning_on_laps_access() -> None:
    class _AuthFailingSession:
        def load(self, **kwargs):
            logging.getLogger("fastf1").warning(
                "Failed to authenticate with Formula 1 account: No F1 account credentials available."
            )

        @property
        def laps(self):
            raise RuntimeError("The data you are trying to access has not been loaded yet.")

    fake_fastf1 = types.SimpleNamespace(
        Cache=types.SimpleNamespace(enable_cache=lambda _path: None),
        get_session=lambda season, event, code: _AuthFailingSession(),
    )

    with patch.dict(sys.modules, {"fastf1": fake_fastf1}):
        with pytest.raises(FastF1LoadError) as exc_info:
            load_session_data(2026, "Abu Dhabi Grand Prix", "R")

    assert exc_info.value.category == "auth"
    assert "F1_USERNAME" in exc_info.value.hint


def test_discover_default_demo_session_searches_2026_then_2025_to_2020() -> None:
    visited_seasons: list[int] = []

    def _fake_schedule(season: int, cache_dir=None) -> pd.DataFrame:
        visited_seasons.append(season)
        return pd.DataFrame(
            [
                {
                    "EventName": f"Test GP {season}",
                    "EventDate": pd.Timestamp(f"{season}-11-01", tz="UTC"),
                }
            ]
        )

    def _fake_load(season: int, event_name: str, session_code: str = "R", cache_dir=None):
        if season == 2020:
            laps = pd.DataFrame(
                {
                    "Driver": ["VER"] * 60,
                    "LapNumber": list(range(1, 61)),
                    "LapTime": [pd.Timedelta(seconds=90.0)] * 60,
                    "Compound": ["MEDIUM"] * 60,
                    "TyreLife": list(range(1, 61)),
                }
            )
            return LoadedSession(
                season=2020,
                event_name=event_name,
                round_number=1,
                session_code="R",
                session_name="Race",
                session_date="2020-11-01",
                laps=laps,
                weather_data=pd.DataFrame(),
                drivers=("VER",),
                total_laps=60,
                field_report=None,  # type: ignore[arg-type]
            )
        raise FastF1LoadError(
            "Unavailable",
            category="unavailable",
            hint="No timing data available.",
            season=season,
            event_name=event_name,
            session_code=session_code,
        )

    with (
        patch("src.data_loader.get_season_schedule", side_effect=_fake_schedule),
        patch("src.data_loader.load_session_data", side_effect=_fake_load),
    ):
        result = discover_default_demo_session(preferred_season=2026)

    assert visited_seasons == [2026, 2025, 2024, 2023, 2022, 2021, 2020]
    assert result.season == 2020
    assert result.event_name == "Test GP 2020"
    assert result.is_fallback is True
    assert "2020" in result.status_message
    assert "2026" in result.status_message
    assert result.checked_seasons == (2026, 2025, 2024, 2023, 2022, 2021, 2020)
