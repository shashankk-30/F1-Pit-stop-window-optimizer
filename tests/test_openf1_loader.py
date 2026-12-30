"""Unit tests for the OpenF1 public API adapter (fully mocked, no live network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from src.openf1_loader import (
    OpenF1LoadError,
    OpenF1SessionRef,
    fetch_openf1_json,
    get_openf1_sessions,
    load_openf1_session_data,
    map_openf1_to_canonical_frames,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def test_map_openf1_to_canonical_frames_maps_fields_and_tyre_age() -> None:
    drivers = [{"driver_number": 1, "name_acronym": "NOR", "team_name": "McLaren"}]
    stints = [
        {"stint_number": 1, "driver_number": 1, "lap_start": 1, "lap_end": 2, "compound": "SOFT", "tyre_age_at_start": 0},
        {"stint_number": 2, "driver_number": 1, "lap_start": 3, "lap_end": 4, "compound": "HARD", "tyre_age_at_start": 1},
    ]
    laps = [
        {
            "driver_number": 1,
            "lap_number": 1,
            "date_start": "2026-12-06T13:00:00+00:00",
            "lap_duration": 92.0,
            "duration_sector_1": 21.0,
            "duration_sector_2": 37.0,
            "duration_sector_3": 34.0,
            "is_pit_out_lap": False,
        },
        {
            "driver_number": 1,
            "lap_number": 2,
            "date_start": "2026-12-06T13:01:32+00:00",
            "lap_duration": 94.5,
            "is_pit_out_lap": False,
        },
        {
            "driver_number": 1,
            "lap_number": 3,
            "date_start": "2026-12-06T13:03:06+00:00",
            "lap_duration": 110.0,
            "is_pit_out_lap": True,
        },
    ]
    weather = [
        {
            "date": "2026-12-06T13:00:00+00:00",
            "track_temperature": 33.0,
            "air_temperature": 26.5,
            "humidity": 60.0,
            "pressure": 1014.0,
            "rainfall": 0,
            "wind_direction": 100,
            "wind_speed": 1.2,
        }
    ]
    laps_df, weather_df = map_openf1_to_canonical_frames(
        drivers_rows=drivers,
        laps_rows=laps,
        stints_rows=stints,
        weather_rows=weather,
        pit_rows=[{"driver_number": 1, "lap_number": 2}],
    )

    assert len(laps_df) == 3
    assert laps_df["Driver"].tolist() == ["NOR", "NOR", "NOR"]
    assert laps_df["Compound"].tolist() == ["SOFT", "SOFT", "HARD"]
    # Stint 2 starts at tyre_age_at_start=1 on lap 3 -> TyreLife=2.0
    assert laps_df["TyreLife"].tolist() == [1.0, 2.0, 2.0]
    assert pd.notna(laps_df.loc[laps_df["LapNumber"] == 2, "PitInTime"].iloc[0])
    assert pd.notna(laps_df.loc[laps_df["LapNumber"] == 3, "PitOutTime"].iloc[0])
    assert weather_df["TrackTemp"].tolist() == [33.0]
    assert weather_df["AirTemp"].tolist() == [26.5]


def test_get_openf1_sessions_rejects_pre_2023_season() -> None:
    with pytest.raises(OpenF1LoadError) as exc_info:
        get_openf1_sessions(2022)
    assert exc_info.value.category == "unsupported_season"


def test_fetch_openf1_json_caches_and_handles_rate_limit_and_network(tmp_path: Path) -> None:
    calls = 0

    def _ok_get(url, params=None, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse(200, [{"session_key": 11436}])

    first = fetch_openf1_json("sessions", {"year": 2026}, cache_dir=tmp_path, http_get=_ok_get)
    second = fetch_openf1_json("sessions", {"year": 2026}, cache_dir=tmp_path, http_get=_ok_get)
    assert first == second == [{"session_key": 11436}]
    assert calls == 1  # second call served from disk cache

    def _rate_limited(url, params=None, timeout=None):
        return _FakeResponse(429, {"detail": "Too many requests"})

    with pytest.raises(OpenF1LoadError) as exc_rl:
        fetch_openf1_json("laps", {"session_key": 1}, cache_dir=tmp_path, max_retries=1, http_get=_rate_limited)
    assert exc_rl.value.category == "rate_limit"

    def _network_fail(url, params=None, timeout=None):
        raise requests.ConnectionError("DNS lookup failed")

    with pytest.raises(OpenF1LoadError) as exc_net:
        fetch_openf1_json("weather", {"session_key": 1}, cache_dir=tmp_path, max_retries=1, http_get=_network_fail)
    assert exc_net.value.category == "network"


def test_load_openf1_session_data_empty_laps_raises_unavailable(tmp_path: Path) -> None:
    ref = OpenF1SessionRef(
        session_key=99999,
        meeting_key=1,
        year=2026,
        event_name="Test GP",
        circuit_short_name="Test",
        session_name="Race",
        session_code="R",
        date_start="2026-12-06T13:00:00+00:00",
        date_end="2026-12-06T15:00:00+00:00",
    )

    def _empty_get(url, params=None, timeout=None):
        return _FakeResponse(200, [])

    with pytest.raises(OpenF1LoadError) as exc_info:
        load_openf1_session_data(ref, cache_dir=tmp_path, http_get=_empty_get)
    assert exc_info.value.category == "unavailable"
