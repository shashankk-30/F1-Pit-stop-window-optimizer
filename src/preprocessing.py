"""Lap data cleaning, weather alignment, and leak-free feature engineering.

Design principles:
- Never silently drop laps: every exclusion criterion gets an explicit flag
  column and is summarized in ``PreparationSummary``.
- Align weather observations with ``direction="backward"`` (as-of join) so a
  lap only sees weather recorded *at or before* the lap start.
- Model fuel load strictly as an explicit, configurable *estimate*—FastF1 does
  not provide measured fuel telemetry.
- Build lagged pace features with ``shift(1)`` so predicting lap ``t`` never
  leaks information from lap ``t`` or future laps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DEFAULT_FUEL_ASSUMPTIONS, FuelAssumptions

SC_VSC_RED_CODES = ("4", "5", "6", "7")


@dataclass(frozen=True)
class PreparationSummary:
    """Audit summary of lap cleaning and confounder flags."""

    total_laps: int
    clean_laps: int
    pit_in_laps: int
    pit_out_laps: int
    lap_one_laps: int
    inaccurate_laps: int
    sc_vsc_red_laps: int
    yellow_flag_laps: int
    missing_time_laps: int
    outlier_laps: int
    weather_aligned_laps: int
    fuel_model_note: str


def _to_seconds(series: pd.Series) -> pd.Series:
    """Convert a pandas timedelta or numeric series into float seconds."""
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.astype(float)
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds()


def _has_status_code(status_series: pd.Series, codes: tuple[str, ...]) -> pd.Series:
    """Check whether any character code in ``codes`` appears in TrackStatus."""
    as_str = status_series.fillna("").astype(str)
    mask = pd.Series(False, index=status_series.index)
    for code in codes:
        mask = mask | as_str.str.contains(code, regex=False)
    return mask


def align_weather_to_laps(
    laps: pd.DataFrame, weather_data: pd.DataFrame | None
) -> tuple[pd.DataFrame, int]:
    """Attach the latest weather reading available at or before each lap.

    Uses ``pd.merge_asof(..., direction="backward")`` on session elapsed time
    (``LapStartTime`` matched against weather ``Time``). This avoids leaking
    future weather readings into earlier laps.
    """
    df = laps.copy()
    weather_cols = ["AirTemp", "TrackTemp", "Humidity", "Rainfall", "WindSpeed"]
    for col in weather_cols:
        if col not in df.columns:
            df[col] = np.nan

    if weather_data is None or weather_data.empty or "Time" not in weather_data.columns:
        return df, 0

    lap_time_col = "LapStartTime" if "LapStartTime" in df.columns else (
        "Time" if "Time" in df.columns else None
    )
    if lap_time_col is None:
        return df, 0

    w = weather_data.copy()
    w["_weather_time_sec"] = _to_seconds(w["Time"])
    # Treat obvious sensor-dropout readings (e.g. OpenF1 TrackTemp == 0.0°C) as missing
    # before the backward as-of join so bogus zeros never corrupt pace predictions.
    if "TrackTemp" in w.columns:
        track_num = pd.to_numeric(w["TrackTemp"], errors="coerce")
        w["TrackTemp"] = track_num.where(track_num > 0.0, np.nan)
    if "AirTemp" in w.columns:
        air_num = pd.to_numeric(w["AirTemp"], errors="coerce")
        w["AirTemp"] = air_num.where(air_num > -10.0, np.nan)
    w = w.dropna(subset=["_weather_time_sec"]).sort_values("_weather_time_sec")
    # Forward-fill strictly in chronological order so each lap only sees prior valid weather
    for tcol in ("TrackTemp", "AirTemp"):
        if tcol in w.columns:
            w[tcol] = w[tcol].ffill()
    if w.empty:
        return df, 0

    keep_w_cols = ["_weather_time_sec"] + [c for c in weather_cols if c in w.columns]
    w = w[keep_w_cols]

    df["_orig_index"] = df.index
    df["_lap_align_sec"] = _to_seconds(df[lap_time_col])

    has_key = df["_lap_align_sec"].notna()
    aligned_part = df.loc[has_key].sort_values("_lap_align_sec")
    missing_part = df.loc[~has_key]

    merged = pd.merge_asof(
        aligned_part.drop(columns=[c for c in weather_cols if c in aligned_part.columns]),
        w,
        left_on="_lap_align_sec",
        right_on="_weather_time_sec",
        direction="backward",
    )

    for col in weather_cols:
        if col not in merged.columns:
            merged[col] = np.nan

    combined = pd.concat([merged, missing_part], ignore_index=True)
    combined = combined.sort_values("_orig_index").drop(
        columns=["_orig_index", "_lap_align_sec", "_weather_time_sec"], errors="ignore"
    )
    combined.index = laps.index

    aligned_count = int(combined["TrackTemp"].notna().sum()) if "TrackTemp" in combined.columns else 0
    return combined, aligned_count


def prepare_laps(
    laps: pd.DataFrame,
    weather_data: pd.DataFrame | None = None,
    fuel_assumptions: FuelAssumptions = DEFAULT_FUEL_ASSUMPTIONS,
    total_laps: int | None = None,
) -> tuple[pd.DataFrame, PreparationSummary]:
    """Clean raw FastF1 laps and engineer leak-free modeling features."""
    if laps is None or laps.empty:
        empty = pd.DataFrame()
        summary = PreparationSummary(
            total_laps=0,
            clean_laps=0,
            pit_in_laps=0,
            pit_out_laps=0,
            lap_one_laps=0,
            inaccurate_laps=0,
            sc_vsc_red_laps=0,
            yellow_flag_laps=0,
            missing_time_laps=0,
            outlier_laps=0,
            weather_aligned_laps=0,
            fuel_model_note="Estimated fuel model not applied (empty lap data).",
        )
        return empty, summary

    df, weather_aligned_laps = align_weather_to_laps(laps, weather_data)

    # Numeric basics
    df["LapNumber"] = pd.to_numeric(df.get("LapNumber"), errors="coerce")
    df["LapTimeSec"] = _to_seconds(df["LapTime"]) if "LapTime" in df.columns else np.nan
    df["Position"] = pd.to_numeric(df.get("Position"), errors="coerce")
    df["Stint"] = pd.to_numeric(df.get("Stint"), errors="coerce").fillna(1).astype(int)

    if "Driver" in df.columns:
        df["Driver"] = df["Driver"].astype(str)
    else:
        df["Driver"] = "UNKNOWN"

    if "Compound" in df.columns:
        df["Compound"] = df["Compound"].fillna("UNKNOWN").astype(str).str.upper()
    else:
        df["Compound"] = "UNKNOWN"

    # Tire age (prefer FastF1 TyreLife, fallback to lap count within stint)
    if "TyreLife" in df.columns:
        tyre_life = pd.to_numeric(df["TyreLife"], errors="coerce")
    else:
        tyre_life = pd.Series(np.nan, index=df.index)

    df = df.sort_values(["Driver", "LapNumber"], kind="mergesort").reset_index(drop=True)
    # Recompute tyre_life fallback after sorting
    stint_lap_counter = df.groupby(["Driver", "Stint"]).cumcount() + 1
    if "TyreLife" in df.columns:
        df["tyre_age_laps"] = pd.to_numeric(df["TyreLife"], errors="coerce").fillna(
            stint_lap_counter
        )
    else:
        df["tyre_age_laps"] = stint_lap_counter.astype(float)

    # Explicit confounder & quality flags
    df["is_pit_in"] = df["PitInTime"].notna() if "PitInTime" in df.columns else False
    df["is_pit_out"] = df["PitOutTime"].notna() if "PitOutTime" in df.columns else False
    df["is_lap_one"] = df["LapNumber"] == 1
    df["is_missing_lap_time"] = df["LapTimeSec"].isna() | (df["LapTimeSec"] <= 0)

    if "IsAccurate" in df.columns:
        # Treat explicit False as inaccurate; leave NaN as False flag only if needed
        df["is_inaccurate"] = df["IsAccurate"].eq(False)
    else:
        df["is_inaccurate"] = False

    if "TrackStatus" in df.columns:
        df["is_sc_vsc_red"] = _has_status_code(df["TrackStatus"], SC_VSC_RED_CODES)
        df["is_yellow_flag"] = _has_status_code(df["TrackStatus"], ("2",))
    else:
        df["is_sc_vsc_red"] = False
        df["is_yellow_flag"] = False

    # Base validity before outlier check
    base_valid = (
        ~df["is_pit_in"]
        & ~df["is_pit_out"]
        & ~df["is_lap_one"]
        & ~df["is_inaccurate"]
        & ~df["is_sc_vsc_red"]
        & ~df["is_missing_lap_time"]
    )

    # Robust session-level outlier flag (> 112% of median base-valid pace)
    if base_valid.any():
        session_median = float(df.loc[base_valid, "LapTimeSec"].median())
        df["is_pace_outlier"] = base_valid & (df["LapTimeSec"] > session_median * 1.12)
    else:
        df["is_pace_outlier"] = False

    df["is_clean_lap"] = base_valid & ~df["is_pace_outlier"]

    # Traffic proxy (approximate): flag when gap to car ahead is small? Only if Time exists.
    df["has_traffic_proxy"] = False
    if "TrackStatus" in df.columns:
        df["track_status_clean"] = df["TrackStatus"].fillna("1").astype(str)
    else:
        df["track_status_clean"] = "UNKNOWN"

    # Estimated fuel load (clearly labeled as ESTIMATED)
    df["estimated_fuel_kg"] = df["LapNumber"].apply(
        lambda lap: fuel_assumptions.estimated_fuel_kg(lap) if pd.notna(lap) else np.nan
    )
    df["estimated_fuel_penalty_sec"] = df["LapNumber"].apply(
        lambda lap: fuel_assumptions.fuel_penalty_sec(lap) if pd.notna(lap) else np.nan
    )
    df["fuel_adjusted_lap_sec"] = df["LapTimeSec"] - df["estimated_fuel_penalty_sec"]

    # Race progress (available at the start of the lap—no future target leakage)
    max_lap = total_laps
    if max_lap is None or max_lap <= 0:
        observed_max = df["LapNumber"].max()
        max_lap = int(observed_max) if pd.notna(observed_max) and observed_max > 0 else 1
    df["race_progress"] = (df["LapNumber"] / float(max_lap)).clip(0.0, 1.0)

    # Leak-free lagged pace features within each (Driver, Stint)
    # Only clean laps contribute to prior pace signals so pit/SC laps don't pollute them.
    df["_clean_lap_time"] = np.where(df["is_clean_lap"], df["LapTimeSec"], np.nan)
    df["_clean_fuel_adj"] = np.where(df["is_clean_lap"], df["fuel_adjusted_lap_sec"], np.nan)

    group = df.groupby(["Driver", "Stint"], sort=False)
    df["prev_lap_sec"] = group["_clean_lap_time"].transform(lambda s: s.ffill().shift(1))
    df["prev_fuel_adj_lap_sec"] = group["_clean_fuel_adj"].transform(lambda s: s.ffill().shift(1))
    df["rolling3_prev_lap_sec"] = group["_clean_lap_time"].transform(
        lambda s: s.ffill().shift(1).rolling(3, min_periods=1).mean()
    )
    df = df.drop(columns=["_clean_lap_time", "_clean_fuel_adj"])

    # Compute estimated tyre degradation delta vs first clean lap in the same stint
    # (for visualization/correlation—NOT used as an input feature to avoid leakage)
    first_clean = (
        df[df["is_clean_lap"]]
        .groupby(["Driver", "Stint"], sort=False)["fuel_adjusted_lap_sec"]
        .transform("first")
    )
    df["stint_deg_vs_start_sec"] = np.nan
    df.loc[df["is_clean_lap"], "stint_deg_vs_start_sec"] = (
        df.loc[df["is_clean_lap"], "fuel_adjusted_lap_sec"] - first_clean
    )

    summary = PreparationSummary(
        total_laps=len(df),
        clean_laps=int(df["is_clean_lap"].sum()),
        pit_in_laps=int(df["is_pit_in"].sum()),
        pit_out_laps=int(df["is_pit_out"].sum()),
        lap_one_laps=int(df["is_lap_one"].sum()),
        inaccurate_laps=int(df["is_inaccurate"].sum()),
        sc_vsc_red_laps=int(df["is_sc_vsc_red"].sum()),
        yellow_flag_laps=int(df["is_yellow_flag"].sum()),
        missing_time_laps=int(df["is_missing_lap_time"].sum()),
        outlier_laps=int(df["is_pace_outlier"].sum()),
        weather_aligned_laps=weather_aligned_laps,
        fuel_model_note=(
            f"ESTIMATED fuel model: {fuel_assumptions.starting_fuel_kg:.1f} kg start, "
            f"{fuel_assumptions.burn_per_lap_kg:.2f} kg/lap burn, "
            f"{fuel_assumptions.fuel_time_penalty_sec_per_kg:.3f} s/kg penalty."
        ),
    )
    return df, summary
