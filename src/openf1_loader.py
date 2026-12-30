"""OpenF1 public REST API loader with local caching and schema mapping.

Data source: https://api.openf1.org/v1 (unofficial community Formula 1 API).
License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0).
Historical coverage: 2023 onwards without authentication (including 2026).

Design principles:
- Never fabricate race data when a season or session is unavailable.
- Cache every JSON response locally in ``.openf1_cache/`` to respect public
  API rate limits and make repeat runs fast and reliable.
- Map OpenF1's actual fields directly to the project's canonical lap/weather
  schema so ``preprocessing.py``, ``modeling.py``, and ``strategy.py`` remain
  reusable without FastF1 or F1TV credentials.
- Direct fuel-load telemetry is NOT provided by OpenF1; fuel mass remains an
  explicit, configurable estimate.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import AVAILABLE_SEASONS, PREFERRED_DEMO_SEASON, PROJECT_ROOT
from src.data_loader import (
    DemoSessionSelection,
    FieldAvailabilityReport,
    LoadedSession,
    inspect_field_availability,
)

OPENF1_BASE_URL = "https://api.openf1.org/v1"
OPENF1_CACHE_DIR = PROJECT_ROOT / ".openf1_cache"
OPENF1_MIN_SEASON = 2023
OPENF1_SUPPORTED_SEASONS: tuple[int, ...] = tuple(
    s for s in AVAILABLE_SEASONS if s >= OPENF1_MIN_SEASON
)

# Friendly mapping from OpenF1 session_name to short session codes
OPENF1_SESSION_CODE_MAP: dict[str, str] = {
    "Race": "R",
    "Sprint": "S",
    "Qualifying": "Q",
    "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SS",
    "Practice 3": "FP3",
    "Practice 2": "FP2",
    "Practice 1": "FP1",
}


class OpenF1LoadError(RuntimeError):
    """Structured error raised when OpenF1 fails to return usable data.

    ``category`` is one of: ``"rate_limit"``, ``"network"``,
    ``"unsupported_season"``, ``"unavailable"``, or ``"unknown"``.
    """

    def __init__(self, message: str, *, category: str, hint: str) -> None:
        super().__init__(message)
        self.category = category
        self.hint = hint


@dataclass(frozen=True)
class OpenF1SessionRef:
    """Reference to an OpenF1 session returned by ``/v1/sessions``."""

    session_key: int
    meeting_key: int | None
    year: int
    event_name: str
    circuit_short_name: str
    session_name: str
    session_code: str
    date_start: str | None
    date_end: str | None


def _cache_path(cache_dir: Path, endpoint: str, params: dict[str, Any]) -> Path:
    """Build a deterministic JSON cache filename for an OpenF1 GET request."""
    canonical = json.dumps(
        {"endpoint": endpoint, "params": params}, sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    safe_ep = endpoint.strip("/").replace("/", "_")
    return cache_dir / f"{safe_ep}_{digest}.json"


def fetch_openf1_json(
    endpoint: str,
    params: dict[str, Any] | None = None,
    *,
    cache_dir: Path | str = OPENF1_CACHE_DIR,
    use_cache: bool = True,
    timeout_sec: float = 25.0,
    max_retries: int = 3,
    http_get: Any | None = None,
) -> list[dict[str, Any]]:
    """GET JSON list from OpenF1 with disk caching and HTTP 429 backoff."""
    query = dict(params or {})
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    target_file = _cache_path(cache_root, endpoint, query)

    if use_cache and target_file.exists():
        try:
            cached = json.loads(target_file.read_text(encoding="utf-8"))
            if isinstance(cached, list):
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    getter = http_get or requests.get
    url = f"{OPENF1_BASE_URL}/{endpoint.lstrip('/')}"
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            resp = getter(url, params=query, timeout=timeout_sec)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise OpenF1LoadError(
                f"Network error contacting OpenF1 endpoint '{endpoint}': {exc}",
                category="network",
                hint=(
                    "Check your internet connection, firewall/proxy settings, or retry "
                    "shortly. Previously cached sessions remain usable offline."
                ),
            ) from exc

        status = getattr(resp, "status_code", 0)
        if status == 429:
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise OpenF1LoadError(
                f"OpenF1 rate limit (HTTP 429) reached on '{endpoint}'.",
                category="rate_limit",
                hint=(
                    "The public OpenF1 API rate-limited repeated unauthenticated requests. "
                    "Wait a few seconds and retry—responses are cached locally in `.openf1_cache/`."
                ),
            )
        if status == 404:
            raise OpenF1LoadError(
                f"OpenF1 endpoint '{endpoint}' returned HTTP 404 for {query}.",
                category="unavailable",
                hint="No data was found for the requested session or parameters.",
            )
        if status >= 400:
            raise OpenF1LoadError(
                f"OpenF1 returned HTTP {status} for '{endpoint}' with {query}.",
                category="unknown",
                hint="Try again later or select another completed session.",
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise OpenF1LoadError(
                f"OpenF1 returned non-JSON content for '{endpoint}'.",
                category="unknown",
                hint="The API response could not be parsed. Try again shortly.",
            ) from exc

        if not isinstance(payload, list):
            # OpenF1 returns {"detail": "..."} on some empty/error responses
            detail = payload.get("detail") if isinstance(payload, dict) else str(payload)
            if isinstance(detail, str) and "no results" in detail.lower():
                return []
            raise OpenF1LoadError(
                f"Unexpected OpenF1 response for '{endpoint}': {detail}",
                category="unavailable",
                hint="No timing rows were returned for this query.",
            )

        try:
            target_file.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass
        return payload

    raise OpenF1LoadError(
        f"Failed to fetch OpenF1 endpoint '{endpoint}': {last_exc}",
        category="network",
        hint="Check your internet connection and retry.",
    )


def _format_event_name(raw_row: dict[str, Any]) -> str:
    """Build a readable event label from an OpenF1 session record."""
    country = str(raw_row.get("country_name") or "").strip()
    location = str(raw_row.get("location") or "").strip()
    circuit = str(raw_row.get("circuit_short_name") or "").strip()
    if location and country and location.lower() != country.lower():
        return f"{country} — {location}"
    return country or location or circuit or f"Session {raw_row.get('session_key')}"


def get_openf1_sessions(
    season: int,
    *,
    session_name: str | None = None,
    cache_dir: Path | str = OPENF1_CACHE_DIR,
    use_cache: bool = True,
    http_get: Any | None = None,
) -> list[OpenF1SessionRef]:
    """Return available OpenF1 sessions for ``season`` (2023–2026)."""
    if season < OPENF1_MIN_SEASON:
        raise OpenF1LoadError(
            f"Season {season} is outside OpenF1's free historical coverage "
            f"(available from {OPENF1_MIN_SEASON} onwards).",
            category="unsupported_season",
            hint=(
                f"Select a season from {OPENF1_MIN_SEASON} through {AVAILABLE_SEASONS[-1]} "
                "for public OpenF1 data (no credentials required)."
            ),
        )

    params: dict[str, Any] = {"year": int(season)}
    if session_name:
        params["session_name"] = session_name

    rows = fetch_openf1_json(
        "sessions",
        params=params,
        cache_dir=cache_dir,
        use_cache=use_cache,
        http_get=http_get,
    )
    if not rows:
        raise OpenF1LoadError(
            f"OpenF1 returned no sessions for the {season} season.",
            category="unavailable",
            hint="This season may not have published sessions yet. Try another season.",
        )

    refs: list[OpenF1SessionRef] = []
    for row in rows:
        sk = row.get("session_key")
        if sk is None:
            continue
        s_name = str(row.get("session_name") or "Unknown").strip()
        refs.append(
            OpenF1SessionRef(
                session_key=int(sk),
                meeting_key=int(row["meeting_key"]) if row.get("meeting_key") is not None else None,
                year=int(row.get("year") or season),
                event_name=_format_event_name(row),
                circuit_short_name=str(row.get("circuit_short_name") or "").strip(),
                session_name=s_name,
                session_code=OPENF1_SESSION_CODE_MAP.get(s_name, s_name),
                date_start=str(row.get("date_start")) if row.get("date_start") else None,
                date_end=str(row.get("date_end")) if row.get("date_end") else None,
            )
        )

    refs.sort(key=lambda r: (r.date_start or "", r.session_key))
    return refs


def _build_stint_lookup(stints: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Group OpenF1 stint rows by ``driver_number`` sorted by ``lap_start``."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in stints:
        dn = row.get("driver_number")
        if dn is None:
            continue
        grouped.setdefault(int(dn), []).append(row)
    for dn in grouped:
        grouped[dn].sort(key=lambda r: (r.get("lap_start") or 0, r.get("stint_number") or 0))
    return grouped


def map_openf1_to_canonical_frames(
    *,
    drivers_rows: list[dict[str, Any]],
    laps_rows: list[dict[str, Any]],
    stints_rows: list[dict[str, Any]],
    weather_rows: list[dict[str, Any]],
    pit_rows: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map raw OpenF1 JSON lists into the project's canonical ``(laps_df, weather_df)``."""
    driver_map: dict[int, dict[str, Any]] = {}
    for row in drivers_rows:
        dn = row.get("driver_number")
        if dn is not None:
            driver_map[int(dn)] = row

    stint_lookup = _build_stint_lookup(stints_rows)

    pit_in_laps: set[tuple[int, int]] = set()
    for row in pit_rows or []:
        dn = row.get("driver_number")
        ln = row.get("lap_number")
        if dn is not None and ln is not None:
            pit_in_laps.add((int(dn), int(ln)))

    # Determine a common UTC session origin for elapsed LapStartTime / weather Time
    lap_dates = [
        pd.to_datetime(r["date_start"], utc=True, errors="coerce")
        for r in laps_rows
        if r.get("date_start")
    ]
    weather_dates = [
        pd.to_datetime(r["date"], utc=True, errors="coerce")
        for r in weather_rows
        if r.get("date")
    ]
    all_valid_dates = [d for d in (lap_dates + weather_dates) if pd.notna(d)]
    origin = min(all_valid_dates) if all_valid_dates else None

    canonical_laps: list[dict[str, Any]] = []
    for row in laps_rows:
        dn_raw = row.get("driver_number")
        ln_raw = row.get("lap_number")
        if dn_raw is None or ln_raw is None:
            continue
        dn = int(dn_raw)
        ln = int(ln_raw)
        drv_info = driver_map.get(dn, {})
        acronym = str(drv_info.get("name_acronym") or dn).upper()
        team = str(drv_info.get("team_name") or "UNKNOWN")

        # Match lap to stint interval
        matched_stint: dict[str, Any] | None = None
        for st in stint_lookup.get(dn, []):
            l_start = st.get("lap_start")
            l_end = st.get("lap_end")
            if l_start is not None and ln >= int(l_start) and (l_end is None or ln <= int(l_end)):
                matched_stint = st
                break

        stint_num = int(matched_stint["stint_number"]) if matched_stint and matched_stint.get("stint_number") is not None else np.nan
        compound = (
            str(matched_stint["compound"]).upper()
            if matched_stint and matched_stint.get("compound")
            else "UNKNOWN"
        )
        if matched_stint and matched_stint.get("lap_start") is not None:
            tyre_age_start = float(matched_stint.get("tyre_age_at_start") or 0.0)
            tyre_life = tyre_age_start + float(ln - int(matched_stint["lap_start"])) + 1.0
            fresh_tyre = tyre_age_start == 0.0
        else:
            tyre_life = np.nan
            fresh_tyre = None

        lap_dur = row.get("lap_duration")
        lap_time = pd.to_timedelta(float(lap_dur), unit="s") if lap_dur is not None else pd.NaT

        date_start_raw = row.get("date_start")
        lap_start_dt = pd.to_datetime(date_start_raw, utc=True, errors="coerce") if date_start_raw else pd.NaT
        if origin is not None and pd.notna(lap_start_dt):
            lap_start_td = lap_start_dt - origin
        else:
            lap_start_td = pd.NaT

        is_pit_out = bool(row.get("is_pit_out_lap"))
        # Infer pit-in from /v1/pit or stint end when driver continues to another stint
        is_pit_in = (dn, ln) in pit_in_laps
        if not is_pit_in and matched_stint is not None:
            driver_stints = stint_lookup.get(dn, [])
            st_end = matched_stint.get("lap_end")
            if st_end is not None and ln == int(st_end) and matched_stint != driver_stints[-1]:
                is_pit_in = True

        s1 = row.get("duration_sector_1")
        s2 = row.get("duration_sector_2")
        s3 = row.get("duration_sector_3")

        canonical_laps.append(
            {
                "Driver": acronym,
                "DriverNumber": str(dn),
                "Team": team,
                "LapNumber": ln,
                "LapTime": lap_time,
                "Stint": stint_num,
                "Compound": compound,
                "TyreLife": tyre_life,
                "FreshTyre": fresh_tyre,
                "PitInTime": pd.Timedelta(0) if is_pit_in else pd.NaT,
                "PitOutTime": pd.Timedelta(0) if is_pit_out else pd.NaT,
                "LapStartTime": lap_start_td,
                "LapStartDate": lap_start_dt,
                "Sector1Time": pd.to_timedelta(float(s1), unit="s") if s1 is not None else pd.NaT,
                "Sector2Time": pd.to_timedelta(float(s2), unit="s") if s2 is not None else pd.NaT,
                "Sector3Time": pd.to_timedelta(float(s3), unit="s") if s3 is not None else pd.NaT,
            }
        )

    laps_df = pd.DataFrame(canonical_laps)

    canonical_weather: list[dict[str, Any]] = []
    for row in weather_rows:
        dt = pd.to_datetime(row.get("date"), utc=True, errors="coerce") if row.get("date") else pd.NaT
        elapsed = (dt - origin) if (origin is not None and pd.notna(dt)) else pd.NaT
        canonical_weather.append(
            {
                "Time": elapsed,
                "AirTemp": row.get("air_temperature"),
                "TrackTemp": row.get("track_temperature"),
                "Humidity": row.get("humidity"),
                "Pressure": row.get("pressure"),
                "Rainfall": row.get("rainfall"),
                "WindDirection": row.get("wind_direction"),
                "WindSpeed": row.get("wind_speed"),
            }
        )
    weather_df = pd.DataFrame(canonical_weather)

    return laps_df, weather_df


def load_openf1_session_data(
    session_ref: OpenF1SessionRef,
    *,
    cache_dir: Path | str = OPENF1_CACHE_DIR,
    use_cache: bool = True,
    http_get: Any | None = None,
) -> LoadedSession:
    """Fetch and map a full OpenF1 session (drivers, laps, stints, weather, pit)."""
    params = {"session_key": int(session_ref.session_key)}
    drivers_rows = fetch_openf1_json("drivers", params, cache_dir=cache_dir, use_cache=use_cache, http_get=http_get)
    laps_rows = fetch_openf1_json("laps", params, cache_dir=cache_dir, use_cache=use_cache, http_get=http_get)
    stints_rows = fetch_openf1_json("stints", params, cache_dir=cache_dir, use_cache=use_cache, http_get=http_get)
    weather_rows = fetch_openf1_json("weather", params, cache_dir=cache_dir, use_cache=use_cache, http_get=http_get)

    pit_rows: list[dict[str, Any]] = []
    try:
        pit_rows = fetch_openf1_json("pit", params, cache_dir=cache_dir, use_cache=use_cache, http_get=http_get)
    except OpenF1LoadError:
        # Non-fatal: pit-in laps are also inferred from stint transitions
        pit_rows = []

    if not laps_rows:
        raise OpenF1LoadError(
            f"OpenF1 returned no lap timing rows for {session_ref.year} "
            f"{session_ref.event_name} ({session_ref.session_name}, session_key={session_ref.session_key}).",
            category="unavailable",
            hint="This session may be upcoming, cancelled, or still awaiting published timing data.",
        )

    laps_df, weather_df = map_openf1_to_canonical_frames(
        drivers_rows=drivers_rows,
        laps_rows=laps_rows,
        stints_rows=stints_rows,
        weather_rows=weather_rows,
        pit_rows=pit_rows,
    )

    drivers = tuple(sorted(laps_df["Driver"].dropna().astype(str).unique().tolist())) if "Driver" in laps_df.columns else ()
    max_lap = pd.to_numeric(laps_df["LapNumber"], errors="coerce").max() if "LapNumber" in laps_df.columns else None
    total_laps = int(max_lap) if pd.notna(max_lap) else None

    base_report = inspect_field_availability(laps_df, weather_df)
    notes = list(base_report.notes)
    notes.append(
        "Source: OpenF1 public API (https://api.openf1.org/v1, CC BY-NC-SA 4.0). "
        "Position, IsAccurate, IsPersonalBest, and TrackStatus are not included in "
        "the base OpenF1 lap/stint/weather join; extreme anomalies and pit laps are "
        "still flagged by preprocessing."
    )
    field_report = FieldAvailabilityReport(
        lap_columns_present=base_report.lap_columns_present,
        lap_columns_missing=base_report.lap_columns_missing,
        weather_available=base_report.weather_available,
        weather_columns_present=base_report.weather_columns_present,
        weather_columns_missing=base_report.weather_columns_missing,
        fuel_load_available=base_report.fuel_load_available,
        notes=tuple(notes),
    )

    session_date = session_ref.date_start[:10] if session_ref.date_start else None
    return LoadedSession(
        season=session_ref.year,
        event_name=session_ref.event_name,
        round_number=None,
        session_code=session_ref.session_code,
        session_name=session_ref.session_name,
        session_date=session_date,
        laps=laps_df,
        weather_data=weather_df,
        drivers=drivers,
        total_laps=total_laps,
        field_report=field_report,
        raw_session=session_ref,
    )


def _is_session_completed(ref: OpenF1SessionRef, now_utc: datetime) -> bool:
    raw = ref.date_end or ref.date_start
    if not raw:
        return False
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(ts):
        return False
    return ts.to_pydatetime() < now_utc


def discover_openf1_demo_session(
    preferred_season: int = PREFERRED_DEMO_SEASON,
    *,
    cache_dir: Path | str = OPENF1_CACHE_DIR,
    use_cache: bool = True,
    http_get: Any | None = None,
) -> tuple[DemoSessionSelection, LoadedSession | None]:
    """Find and load the latest completed Race session from OpenF1 (2026 preferred)."""
    now_utc = datetime.now(timezone.utc)
    ordered_seasons = [preferred_season] + [
        s for s in sorted(OPENF1_SUPPORTED_SEASONS, reverse=True) if s != preferred_season
    ]
    checked: list[int] = []
    preferred_reason: str | None = None
    last_category: str | None = None
    last_hint: str | None = None

    for season in ordered_seasons:
        checked.append(season)
        try:
            races = get_openf1_sessions(
                season,
                session_name="Race",
                cache_dir=cache_dir,
                use_cache=use_cache,
                http_get=http_get,
            )
        except OpenF1LoadError as exc:
            last_category = exc.category
            last_hint = exc.hint
            if season == preferred_season:
                preferred_reason = f"{preferred_season} OpenF1 sessions unavailable ({exc.category}): {exc}"
            continue

        completed = [r for r in races if _is_session_completed(r, now_utc)]
        if not completed:
            last_category = "unavailable"
            last_hint = f"No completed Race sessions found for {season} on OpenF1."
            if season == preferred_season:
                preferred_reason = last_hint
            continue

        for ref in reversed(completed[-3:]):
            try:
                loaded = load_openf1_session_data(
                    ref, cache_dir=cache_dir, use_cache=use_cache, http_get=http_get
                )
            except OpenF1LoadError as exc:
                last_category = exc.category
                last_hint = exc.hint
                if season == preferred_season and preferred_reason is None:
                    preferred_reason = (
                        f"{preferred_season} {ref.event_name} Race unavailable ({exc.category}): {exc}"
                    )
                continue

            has_laps = len(loaded.laps["LapTime"].dropna()) >= 50 if "LapTime" in loaded.laps.columns else False
            has_comp = len(loaded.laps["Compound"].dropna()) >= 50 if "Compound" in loaded.laps.columns else False
            if has_laps and has_comp:
                is_fallback = season != preferred_season
                msg = (
                    f"OpenF1 demo loaded: {season} {loaded.event_name} ({loaded.session_name})."
                    if not is_fallback
                    else (
                        f"OpenF1 fallback demo loaded: {season} {loaded.event_name} ({loaded.session_name}). "
                        f"Preferred season {preferred_season} was unavailable."
                    )
                )
                return (
                    DemoSessionSelection(
                        season=season,
                        event_name=loaded.event_name,
                        session_code=loaded.session_code,
                        is_fallback=is_fallback,
                        status_message=msg,
                        preferred_season_reason=preferred_reason,
                        checked_seasons=tuple(checked),
                        last_error_category=last_category if is_fallback else None,
                        actionable_hint=last_hint if is_fallback else None,
                    ),
                    loaded,
                )

    return (
        DemoSessionSelection(
            season=None,
            event_name=None,
            session_code=None,
            is_fallback=True,
            status_message=(
                f"Could not load a usable Race session from OpenF1 after checking seasons: "
                f"{', '.join(str(s) for s in checked)}."
            ),
            preferred_season_reason=preferred_reason,
            checked_seasons=tuple(checked),
            last_error_category=last_category,
            actionable_hint=last_hint,
        ),
        None,
    )
