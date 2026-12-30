"""FastF1 data loading and caching utilities.

Uses publicly accessible Formula 1 timing data via FastF1. All downloads are
cached locally in ``.fastf1_cache/``. No synthetic/fabricated data is ever
substituted when a season, event, or session is unavailable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import AVAILABLE_SEASONS, CACHE_DIR, PREFERRED_DEMO_SEASON

# Common FastF1 session identifiers in race-weekend order (most relevant first)
RACE_LIKE_SESSION_ORDER: tuple[str, ...] = ("R", "S", "Q", "SQ", "SS", "FP3", "FP2", "FP1")

SESSION_NAME_MAP: dict[str, str] = {
    "R": "Race",
    "S": "Sprint",
    "Q": "Qualifying",
    "SQ": "Sprint Qualifying",
    "SS": "Sprint Shootout",
    "FP3": "Practice 3",
    "FP2": "Practice 2",
    "FP1": "Practice 1",
}

EXPECTED_LAP_COLUMNS: tuple[str, ...] = (
    "Driver",
    "DriverNumber",
    "Team",
    "LapNumber",
    "LapTime",
    "Stint",
    "Compound",
    "TyreLife",
    "FreshTyre",
    "PitInTime",
    "PitOutTime",
    "Position",
    "TrackStatus",
    "IsAccurate",
    "IsPersonalBest",
    "LapStartTime",
    "LapStartDate",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
)

EXPECTED_WEATHER_COLUMNS: tuple[str, ...] = (
    "Time",
    "AirTemp",
    "TrackTemp",
    "Humidity",
    "Pressure",
    "Rainfall",
    "WindDirection",
    "WindSpeed",
)


@dataclass(frozen=True)
class FieldAvailabilityReport:
    """Actual column/field availability observed in a loaded FastF1 session."""

    lap_columns_present: tuple[str, ...]
    lap_columns_missing: tuple[str, ...]
    weather_available: bool
    weather_columns_present: tuple[str, ...]
    weather_columns_missing: tuple[str, ...]
    fuel_load_available: bool = False  # FastF1 generally does not provide measured fuel mass
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class LoadedSession:
    """Container for a loaded FastF1 session and metadata."""

    season: int
    event_name: str
    round_number: int | None
    session_code: str
    session_name: str
    session_date: str | None
    laps: pd.DataFrame
    weather_data: pd.DataFrame
    drivers: tuple[str, ...]
    total_laps: int | None
    field_report: FieldAvailabilityReport
    raw_session: Any | None = None


class FastF1LoadError(RuntimeError):
    """Structured error raised when FastF1 fails to load a session.

    ``category`` is one of: ``"auth"``, ``"network"``, ``"unavailable"``,
    or ``"unknown"``.
    """

    def __init__(
        self,
        message: str,
        *,
        category: str,
        hint: str,
        season: int,
        event_name: str,
        session_code: str,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.hint = hint
        self.season = season
        self.event_name = event_name
        self.session_code = session_code


class _FastF1LogCapture(logging.Handler):
    """Temporarily capture FastF1 warning/error messages during session.load."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:
            pass


_AUTH_PATTERNS: tuple[str, ...] = (
    "no f1 account credentials",
    "failed to authenticate",
    "f1_username",
    "f1_password",
    "unauthorized",
    "forbidden",
    "401",
    "403",
    "authentication",
)

_NETWORK_PATTERNS: tuple[str, ...] = (
    "getaddrinfo",
    "connectionerror",
    "newconnectionerror",
    "maxretryerror",
    "timed out",
    "timeout",
    "name or service not known",
    "failed to establish a new connection",
    "network is unreachable",
    "connection reset",
    "ssl",
    "proxy",
    "urlerror",
)

_UNAVAILABLE_PATTERNS: tuple[str, ...] = (
    "data you are trying to access has not been loaded",
    "datanotloadederror",
    "no lap timing data",
    "session has not started",
    "no events",
    "not found",
    "404",
    "no data available",
)


def classify_fastf1_error(
    exc: Exception | None,
    captured_logs: list[str] | tuple[str, ...] = (),
) -> tuple[str, str]:
    """Classify a FastF1 load failure and return ``(category, actionable_hint)``."""
    parts: list[str] = []
    if exc is not None:
        parts.append(type(exc).__name__)
        parts.append(str(exc))
    parts.extend(captured_logs)
    blob = " | ".join(parts).lower()

    if any(pat in blob for pat in _AUTH_PATTERNS):
        return (
            "auth",
            "FastF1 3.10+ requires an authenticated Formula 1 account with an active F1TV "
            "subscription for detailed timing/tire/weather feeds on newer seasons (2023–2026). "
            "Do not share or commit credentials in git. To authenticate locally in PowerShell, "
            "run `python -m fastf1 auth f1tv --authenticate` (check with `--status`), or set "
            "`$env:F1_USERNAME` and `$env:F1_PASSWORD` in your local shell before running Streamlit.",
        )
    if any(pat in blob for pat in _NETWORK_PATTERNS):
        return (
            "network",
            "A network or connection error occurred while contacting FastF1 backends. "
            "Check your internet connection, firewall/proxy settings, or retry once the "
            "remote API is reachable.",
        )
    if any(pat in blob for pat in _UNAVAILABLE_PATTERNS):
        return (
            "unavailable",
            "No usable timing data is currently available for this session (it may be "
            "upcoming, incomplete, or missing from the FastF1/Ergast backend). Try a "
            "different completed event or season.",
        )
    return (
        "unknown",
        "An unexpected error occurred while loading data from FastF1. Check the error "
        "details and try refreshing or selecting another session.",
    )


@dataclass(frozen=True)
class DemoSessionSelection:
    """Result of selecting the default demo session (2026 preferred)."""

    season: int | None
    event_name: str | None
    session_code: str | None
    is_fallback: bool
    status_message: str
    preferred_season_reason: str | None = None
    checked_seasons: tuple[int, ...] = ()
    last_error_category: str | None = None
    actionable_hint: str | None = None


def enable_cache(cache_dir: Path | str = CACHE_DIR) -> Path:
    """Enable FastF1 disk caching and return the cache path."""
    import fastf1

    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(path))
    return path


def get_season_schedule(season: int, cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """Return the FastF1 event schedule for ``season`` (excluding testing)."""
    if season not in AVAILABLE_SEASONS:
        raise ValueError(
            f"Season {season} is outside the supported range "
            f"({AVAILABLE_SEASONS[0]}–{AVAILABLE_SEASONS[-1]})."
        )

    import fastf1

    enable_cache(cache_dir)
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    if schedule is None or schedule.empty:
        raise RuntimeError(f"FastF1 returned no events for the {season} season.")

    # Filter out pre-season testing if FastF1 labels it inside the schedule
    if "EventFormat" in schedule.columns:
        schedule = schedule[schedule["EventFormat"].astype(str).str.lower() != "testing"].copy()
    if "RoundNumber" in schedule.columns:
        schedule = schedule[schedule["RoundNumber"].fillna(0) > 0].copy()

    if schedule.empty:
        raise RuntimeError(f"No Grand Prix events were returned by FastF1 for {season}.")

    return schedule.reset_index(drop=True)


def list_event_sessions(event_row: pd.Series) -> list[tuple[str, str]]:
    """Return ``(session_code, display_name)`` pairs declared in a schedule row."""
    found: list[tuple[str, str]] = []
    reverse_map = {v.lower(): k for k, v in SESSION_NAME_MAP.items()}

    for i in range(1, 6):
        col = f"Session{i}"
        if col not in event_row.index:
            continue
        raw_name = event_row.get(col)
        if pd.isna(raw_name) or not str(raw_name).strip():
            continue
        name = str(raw_name).strip()
        code = reverse_map.get(name.lower(), name)
        found.append((code, name))

    # Put Race first if present, then keep logical order
    def _sort_key(item: tuple[str, str]) -> int:
        code = item[0]
        if code in RACE_LIKE_SESSION_ORDER:
            return RACE_LIKE_SESSION_ORDER.index(code)
        return len(RACE_LIKE_SESSION_ORDER)

    found.sort(key=_sort_key)
    return found


def inspect_field_availability(
    laps: pd.DataFrame, weather_data: pd.DataFrame | None
) -> FieldAvailabilityReport:
    """Inspect which expected fields actually exist and contain data."""
    lap_cols = set(laps.columns) if laps is not None else set()
    lap_present = tuple(c for c in EXPECTED_LAP_COLUMNS if c in lap_cols)
    lap_missing = tuple(c for c in EXPECTED_LAP_COLUMNS if c not in lap_cols)

    weather_df = weather_data if weather_data is not None else pd.DataFrame()
    weather_cols = set(weather_df.columns)
    weather_present = tuple(c for c in EXPECTED_WEATHER_COLUMNS if c in weather_cols)
    weather_missing = tuple(c for c in EXPECTED_WEATHER_COLUMNS if c not in weather_cols)
    weather_available = not weather_df.empty and "TrackTemp" in weather_cols

    # FastF1 does not expose direct fuel-load telemetry in standard lap timing tables
    fuel_col_candidates = [c for c in lap_cols if "fuel" in c.lower()]
    fuel_available = bool(fuel_col_candidates)

    notes: list[str] = []
    if not fuel_available:
        notes.append(
            "Direct fuel-load telemetry is not present in FastF1 lap data. "
            "Fuel mass is modeled as a configurable ESTIMATE only."
        )
    if not weather_available:
        notes.append(
            "Track temperature / weather data is unavailable or empty for this session."
        )
    if "Compound" in lap_cols and laps["Compound"].dropna().empty:
        notes.append("The 'Compound' column exists but contains no non-null values.")
    if "TyreLife" in lap_cols and laps["TyreLife"].dropna().empty:
        notes.append("The 'TyreLife' column exists but contains no non-null values.")

    return FieldAvailabilityReport(
        lap_columns_present=lap_present,
        lap_columns_missing=lap_missing,
        weather_available=weather_available,
        weather_columns_present=weather_present,
        weather_columns_missing=weather_missing,
        fuel_load_available=fuel_available,
        notes=tuple(notes),
    )


def load_session_data(
    season: int,
    event_name: str,
    session_code: str = "R",
    cache_dir: Path | str = CACHE_DIR,
) -> LoadedSession:
    """Load a FastF1 session with laps and weather (no heavy car telemetry)."""
    if season not in AVAILABLE_SEASONS:
        raise ValueError(
            f"Season {season} is outside the supported range "
            f"({AVAILABLE_SEASONS[0]}–{AVAILABLE_SEASONS[-1]})."
        )

    import fastf1

    enable_cache(cache_dir)

    try:
        session = fastf1.get_session(season, event_name, session_code)
    except Exception as exc:
        category, hint = classify_fastf1_error(exc)
        raise FastF1LoadError(
            f"Failed to initialize FastF1 session {season} {event_name} ({session_code}): {exc}",
            category=category,
            hint=hint,
            season=season,
            event_name=event_name,
            session_code=session_code,
        ) from exc

    log_capture = _FastF1LogCapture()
    fastf1_logger = logging.getLogger("fastf1")
    fastf1_logger.addHandler(log_capture)
    try:
        session.load(laps=True, telemetry=False, weather=True, messages=False)
    except Exception as exc:
        category, hint = classify_fastf1_error(exc, log_capture.messages)
        raise FastF1LoadError(
            f"FastF1 failed while loading {season} {event_name} ({session_code}): {exc}",
            category=category,
            hint=hint,
            season=season,
            event_name=event_name,
            session_code=session_code,
        ) from exc
    finally:
        fastf1_logger.removeHandler(log_capture)

    try:
        laps = getattr(session, "laps", None)
    except Exception as exc:
        category, hint = classify_fastf1_error(exc, log_capture.messages)
        raise FastF1LoadError(
            f"FastF1 loaded metadata for {season} {event_name} ({session_code}), "
            f"but lap timing data was not loaded: {exc}",
            category=category,
            hint=hint,
            season=season,
            event_name=event_name,
            session_code=session_code,
        ) from exc

    if laps is None or laps.empty:
        category, hint = classify_fastf1_error(None, log_capture.messages)
        if category == "unknown":
            category = "unavailable"
            hint = (
                "No lap timing data is currently available for this session (it may be "
                "upcoming, incomplete, or empty in FastF1). Try a different completed "
                "event or season."
            )
        raise FastF1LoadError(
            f"FastF1 loaded {season} {event_name} ({session_code}), "
            "but no lap timing data is available yet.",
            category=category,
            hint=hint,
            season=season,
            event_name=event_name,
            session_code=session_code,
        )

    laps_df = pd.DataFrame(laps).copy()
    weather_raw = getattr(session, "weather_data", None)
    weather_df = pd.DataFrame(weather_raw).copy() if weather_raw is not None else pd.DataFrame()

    event_meta = getattr(session, "event", {})
    round_num_val = event_meta.get("RoundNumber") if hasattr(event_meta, "get") else None
    round_number = int(round_num_val) if pd.notna(round_num_val) else None

    session_date_val = getattr(session, "date", None)
    session_date = (
        session_date_val.strftime("%Y-%m-%d")
        if hasattr(session_date_val, "strftime")
        else (str(session_date_val) if session_date_val is not None else None)
    )

    drivers: tuple[str, ...] = ()
    if "Driver" in laps_df.columns:
        drivers = tuple(sorted(laps_df["Driver"].dropna().astype(str).unique().tolist()))

    total_laps_raw = getattr(session, "total_laps", None)
    total_laps = int(total_laps_raw) if pd.notna(total_laps_raw) and total_laps_raw else None
    if total_laps is None and "LapNumber" in laps_df.columns:
        max_lap = pd.to_numeric(laps_df["LapNumber"], errors="coerce").max()
        total_laps = int(max_lap) if pd.notna(max_lap) else None

    field_report = inspect_field_availability(laps_df, weather_df)
    session_name = SESSION_NAME_MAP.get(session_code, str(getattr(session, "name", session_code)))

    return LoadedSession(
        season=season,
        event_name=str(event_meta.get("EventName", event_name))
        if hasattr(event_meta, "get")
        else event_name,
        round_number=round_number,
        session_code=session_code,
        session_name=session_name,
        session_date=session_date,
        laps=laps_df,
        weather_data=weather_df,
        drivers=drivers,
        total_laps=total_laps,
        field_report=field_report,
        raw_session=session,
    )


def _is_event_in_past(event_row: pd.Series, now_utc: datetime) -> bool:
    """Return True if the event date is strictly before ``now_utc``."""
    event_date = event_row.get("EventDate")
    if pd.isna(event_date):
        return False
    ts = pd.Timestamp(event_date)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.to_pydatetime() < now_utc


def _has_usable_lap_and_tyre_data(laps: pd.DataFrame) -> bool:
    """Check whether a session has enough valid laps and tire compound data."""
    if laps is None or laps.empty:
        return False
    required = {"Driver", "LapNumber", "LapTime", "Compound", "TyreLife"}
    if not required.issubset(set(laps.columns)):
        return False
    valid_times = laps["LapTime"].dropna()
    valid_compounds = laps["Compound"].dropna()
    return len(valid_times) >= 50 and len(valid_compounds) >= 50


def discover_default_demo_session(
    preferred_season: int = PREFERRED_DEMO_SEASON,
    fallback_seasons: tuple[int, ...] | None = None,
    cache_dir: Path | str = CACHE_DIR,
) -> DemoSessionSelection:
    """Find a completed demo Race session, preferring ``preferred_season``.

    When ``fallback_seasons`` is omitted, searches all other supported seasons
    in descending order (2025 through 2020 when ``preferred_season=2026``).

    Never fabricates availability: if ``preferred_season`` cannot be loaded,
    returns the concrete reason and falls back to the most recent loadable
    season/event/session with ``is_fallback=True``.
    """
    now_utc = datetime.now(timezone.utc)
    preferred_reason: str | None = None
    last_error_category: str | None = None
    last_hint: str | None = None

    if fallback_seasons is None:
        ordered_fallbacks = tuple(
            s for s in sorted(AVAILABLE_SEASONS, reverse=True) if s != preferred_season
        )
    else:
        ordered_fallbacks = tuple(
            s for s in sorted(set(fallback_seasons), reverse=True) if s != preferred_season
        )

    seasons_to_try: tuple[int, ...] = (preferred_season,) + ordered_fallbacks
    checked_seasons: list[int] = []

    for season in seasons_to_try:
        checked_seasons.append(season)
        try:
            schedule = get_season_schedule(season, cache_dir=cache_dir)
        except Exception as exc:
            cat, hint = classify_fastf1_error(exc)
            last_error_category = cat
            last_hint = hint
            if season == preferred_season:
                preferred_reason = (
                    f"{preferred_season} schedule could not be loaded from FastF1 ({cat}): {exc}"
                )
            continue

        completed = schedule[schedule.apply(lambda r: _is_event_in_past(r, now_utc), axis=1)]
        if completed.empty:
            last_error_category = "unavailable"
            last_hint = "No completed Grand Prix events were found for the checked season(s)."
            if season == preferred_season:
                preferred_reason = (
                    f"No completed {preferred_season} Grand Prix events were found as of "
                    f"{now_utc.strftime('%Y-%m-%d')}."
                )
            continue

        # Check most recent completed events first (try up to 3 per season to avoid slow startup)
        for _, row in completed.iloc[::-1].head(3).iterrows():
            event_name = str(row["EventName"])
            try:
                loaded = load_session_data(
                    season=season,
                    event_name=event_name,
                    session_code="R",
                    cache_dir=cache_dir,
                )
            except FastF1LoadError as exc:
                last_error_category = exc.category
                last_hint = exc.hint
                if season == preferred_season and preferred_reason is None:
                    preferred_reason = (
                        f"{preferred_season} {event_name} Race could not be loaded "
                        f"({exc.category}): {exc}"
                    )
                continue
            except Exception as exc:
                cat, hint = classify_fastf1_error(exc)
                last_error_category = cat
                last_hint = hint
                if season == preferred_season and preferred_reason is None:
                    preferred_reason = (
                        f"{preferred_season} {event_name} Race could not be loaded "
                        f"({cat}): {exc}"
                    )
                continue

            if _has_usable_lap_and_tyre_data(loaded.laps):
                is_fallback = season != preferred_season
                if is_fallback:
                    msg = (
                        f"Fallback demo loaded: {season} {loaded.event_name} (Race). "
                        f"Preferred season {preferred_season} was unavailable."
                    )
                else:
                    msg = f"Demo loaded: {season} {loaded.event_name} (Race)."
                return DemoSessionSelection(
                    season=season,
                    event_name=loaded.event_name,
                    session_code="R",
                    is_fallback=is_fallback,
                    status_message=msg,
                    preferred_season_reason=preferred_reason,
                    checked_seasons=tuple(checked_seasons),
                    last_error_category=last_error_category if is_fallback else None,
                    actionable_hint=last_hint if is_fallback else None,
                )

            last_error_category = "unavailable"
            last_hint = (
                "Loaded sessions lacked enough valid lap timing and tire compound rows."
            )
            if season == preferred_season and preferred_reason is None:
                preferred_reason = (
                    f"{preferred_season} {event_name} Race did not have enough valid "
                    "lap and tire compound data."
                )

    checked_label = ", ".join(str(s) for s in checked_seasons)
    return DemoSessionSelection(
        season=None,
        event_name=None,
        session_code=None,
        is_fallback=True,
        status_message=(
            f"Could not load a usable demo session from FastF1 after checking seasons: "
            f"{checked_label}. Select a season/event manually or review the error details below."
        ),
        preferred_season_reason=preferred_reason,
        checked_seasons=tuple(checked_seasons),
        last_error_category=last_error_category,
        actionable_hint=last_hint,
    )
