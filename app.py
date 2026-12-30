"""Streamlit 'Race Wall' dashboard for the F1 Pit-Stop Window Optimizer.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    AVAILABLE_SEASONS,
    COMPOUND_COLORS,
    DEFAULT_FUEL_ASSUMPTIONS,
    DEFAULT_STRATEGY_ASSUMPTIONS,
    PREFERRED_DEMO_SEASON,
    PROJECT_ROOT,
    FuelAssumptions,
    StrategyAssumptions,
)
from src.data_loader import (
    DemoSessionSelection,
    FastF1LoadError,
    LoadedSession,
    discover_default_demo_session,
    get_season_schedule,
    list_event_sessions,
    load_session_data,
)
from src.modeling import (
    TrainedPaceModels,
    forecast_stint_pace,
    load_trained_models,
    train_pace_models,
)
from src.openf1_loader import (
    OPENF1_MIN_SEASON,
    OpenF1LoadError,
    OpenF1SessionRef,
    discover_openf1_demo_session,
    get_openf1_sessions,
    load_openf1_session_data,
)
from src.preprocessing import prepare_laps
from src.strategy import StrategyScenarioInput, compare_undercut_overcut

DEMO_MODEL_PATH = PROJECT_ROOT / ".models" / "demo_pace_models.joblib"
DATA_SOURCE_OPENF1 = "OpenF1 Public API (No Credentials)"
DATA_SOURCE_FASTF1 = "FastF1 (Optional — 2023+ needs F1TV)"

st.set_page_config(
    page_title="F1 Pit-Stop Window Optimizer",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark race-wall styling
st.markdown(
    """
    <style>
    .metric-card {
        background: #141821;
        border: 1px solid #262c3a;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #9aa4b2;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f3f4f6;
    }
    .compound-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #111827;
        margin-left: 6px;
    }
    @media (max-width: 768px) {
        .metric-card { padding: 10px 12px; }
        .metric-value { font-size: 1.1rem; }
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_demo_selection() -> DemoSessionSelection:
    return discover_default_demo_session(preferred_season=PREFERRED_DEMO_SEASON)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_schedule(season: int) -> pd.DataFrame:
    return get_season_schedule(season)


@st.cache_resource(show_spinner=False)
def cached_session(season: int, event_name: str, session_code: str) -> LoadedSession:
    return load_session_data(season=season, event_name=event_name, session_code=session_code)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_openf1_demo() -> tuple[DemoSessionSelection, LoadedSession | None]:
    return discover_openf1_demo_session(preferred_season=PREFERRED_DEMO_SEASON)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_openf1_sessions(season: int) -> list[OpenF1SessionRef]:
    return get_openf1_sessions(season)


@st.cache_resource(show_spinner=False)
def cached_openf1_session_data(session_ref: OpenF1SessionRef) -> LoadedSession:
    return load_openf1_session_data(session_ref)


def _compound_badge(compound: str) -> str:
    comp = str(compound or "UNKNOWN").upper()
    color = COMPOUND_COLORS.get(comp, "#8E9AAF")
    text_color = "#FFFFFF" if comp in {"SOFT", "WET", "INTERMEDIATE"} else "#111827"
    return (
        f'<span class="compound-pill" style="background:{color};color:{text_color};">'
        f"{comp}</span>"
    )


def _format_lap_time(sec: float | None) -> str:
    if sec is None or pd.isna(sec):
        return "N/A"
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins}:{rem:06.3f}"


def main() -> None:
    st.title("🏎️ F1 Pit-Stop Window Optimizer")
    st.caption(
        "Interactive race-wall dashboard powered by the public **OpenF1 API** "
        "(CC BY-NC-SA 4.0, no F1TV credentials required; FastF1 optional). "
        "Separates **observed timing**, **ML pace prediction**, and **scenario-based strategy simulation**."
    )

    # Sidebar: data source selector first
    with st.sidebar:
        st.header("Session Selection")
        data_source = st.radio(
            "Data Source",
            options=[DATA_SOURCE_OPENF1, DATA_SOURCE_FASTF1],
            index=0,
            help=(
                "OpenF1 provides free historical data for 2023–2026 with no credentials. "
                "FastF1 is optional (2022 and earlier load unauthenticated; 2023–2026 require F1TV auth)."
            ),
        )

    is_openf1 = data_source == DATA_SOURCE_OPENF1
    demo_state_key = "openf1_demo_selection" if is_openf1 else "fastf1_demo_selection"

    # 1. Discover default demo session (2026 preferred, honest fallback if unavailable)
    if demo_state_key not in st.session_state:
        with st.spinner(
            f"Checking {'OpenF1' if is_openf1 else 'FastF1'} for a completed {PREFERRED_DEMO_SEASON} demo session…"
        ):
            if is_openf1:
                sel, preloaded = cached_openf1_demo()
                st.session_state[demo_state_key] = sel
                if preloaded is not None:
                    st.session_state["loaded_session"] = preloaded
                    st.session_state["active_session_key"] = (
                        "openf1",
                        preloaded.season,
                        preloaded.event_name,
                        preloaded.session_code,
                    )
            else:
                st.session_state[demo_state_key] = cached_demo_selection()

    demo: DemoSessionSelection = st.session_state[demo_state_key]

    if demo.is_fallback and demo.season is not None:
        reason_text = f" Reason: {demo.preferred_season_reason}" if demo.preferred_season_reason else ""
        st.warning(
            f"**Demo fallback active:** Showing **{demo.season} {demo.event_name} (Race)** "
            f"instead of {PREFERRED_DEMO_SEASON}.{reason_text} "
            f"You can still select **{PREFERRED_DEMO_SEASON}** in the sidebar."
        )
    elif demo.season is None:
        details = [demo.status_message]
        if demo.preferred_season_reason:
            details.append(f"**{PREFERRED_DEMO_SEASON} detail:** {demo.preferred_season_reason}")
        if demo.actionable_hint:
            details.append(f"**Suggested action:** {demo.actionable_hint}")
        st.error("\n\n".join(details))

    # 2. Sidebar season / event / session selectors
    with st.sidebar:
        default_season = demo.season if demo.season in AVAILABLE_SEASONS else PREFERRED_DEMO_SEASON
        season = st.selectbox(
            "Season (2020–2026)",
            options=AVAILABLE_SEASONS[::-1],  # 2026 down to 2020
            index=AVAILABLE_SEASONS[::-1].index(default_season),
            help=(
                f"Seasons 2020–2026 are selectable. OpenF1 free historical data starts in "
                f"{OPENF1_MIN_SEASON}; earlier seasons show an explanation rather than invented data."
            ),
        )

        selected_event_name: str | None = None
        selected_session_code: str | None = None
        selected_openf1_ref: OpenF1SessionRef | None = None

        if is_openf1:
            if season < OPENF1_MIN_SEASON:
                st.warning(
                    f"OpenF1's free historical API covers **{OPENF1_MIN_SEASON}–{AVAILABLE_SEASONS[-1]}**. "
                    f"Season **{season}** is unavailable on OpenF1. "
                    "Switch to a 2023–2026 season, or choose the optional FastF1 source."
                )
            else:
                try:
                    with st.spinner(f"Loading {season} sessions from OpenF1…"):
                        openf1_refs = cached_openf1_sessions(season)
                except OpenF1LoadError as exc:
                    loaded_fallback = st.session_state.get("loaded_session")
                    if (
                        loaded_fallback is not None
                        and loaded_fallback.season == season
                        and isinstance(loaded_fallback.raw_session, OpenF1SessionRef)
                    ):
                        openf1_refs = [loaded_fallback.raw_session]
                        st.info(
                            f"Using cached **{season} {loaded_fallback.event_name} "
                            f"({loaded_fallback.session_name})** offline (full session list "
                            f"unavailable: {exc.category})."
                        )
                    else:
                        st.error(f"**OpenF1 ({exc.category})**: {exc}\n\n{exc.hint}")
                        openf1_refs = []
                except Exception as exc:
                    st.error(f"Could not load {season} sessions from OpenF1: {exc}")
                    openf1_refs = []

                if openf1_refs:
                    event_names = list(dict.fromkeys(r.event_name for r in openf1_refs))
                    default_event_idx = len(event_names) - 1
                    if demo.event_name in event_names and season == demo.season:
                        default_event_idx = event_names.index(demo.event_name)
                    selected_event_name = st.selectbox(
                        "Grand Prix Event",
                        options=event_names,
                        index=default_event_idx,
                    )

                    event_refs = [r for r in openf1_refs if r.event_name == selected_event_name]
                    labels = [f"{r.session_name} ({r.session_code})" for r in event_refs]
                    codes = [r.session_code for r in event_refs]
                    default_sess_idx = codes.index("R") if "R" in codes else 0
                    if (
                        demo.session_code in codes
                        and season == demo.season
                        and selected_event_name == demo.event_name
                    ):
                        default_sess_idx = codes.index(demo.session_code)
                    chosen_label = st.selectbox("Session", options=labels, index=default_sess_idx)
                    selected_openf1_ref = event_refs[labels.index(chosen_label)]
                    selected_session_code = selected_openf1_ref.session_code
        else:
            schedule_df: pd.DataFrame | None = None
            try:
                with st.spinner(f"Loading {season} schedule from FastF1…"):
                    schedule_df = cached_schedule(season)
            except Exception as exc:
                st.error(f"Could not load the {season} event schedule from FastF1: {exc}")

            if schedule_df is not None and not schedule_df.empty:
                event_names = schedule_df["EventName"].astype(str).tolist()
                default_event_idx = 0
                if demo.event_name in event_names and season == demo.season:
                    default_event_idx = event_names.index(demo.event_name)
                selected_event_name = st.selectbox(
                    "Grand Prix Event",
                    options=event_names,
                    index=default_event_idx,
                )

                event_row = schedule_df[schedule_df["EventName"].astype(str) == selected_event_name].iloc[0]
                session_options = list_event_sessions(event_row)
                if session_options:
                    labels = [f"{name} ({code})" for code, name in session_options]
                    codes = [code for code, _ in session_options]
                    default_sess_idx = codes.index("R") if "R" in codes else 0
                    if demo.session_code in codes and season == demo.season and selected_event_name == demo.event_name:
                        default_sess_idx = codes.index(demo.session_code)
                    chosen_label = st.selectbox("Session", options=labels, index=default_sess_idx)
                    selected_session_code = codes[labels.index(chosen_label)]
                else:
                    st.warning("No sessions listed in the FastF1 schedule for this event.")

        load_clicked = st.button("Load / Refresh Session", type="primary", width="stretch")

        st.divider()
        st.header("Estimated Fuel Model")
        st.caption(
            "⚠️ **ESTIMATED — NOT MEASURED.** Neither OpenF1 nor FastF1 provides direct fuel-load "
            "telemetry. Adjust assumptions to test sensitivity."
        )
        start_fuel_kg = st.slider(
            "Starting fuel (kg, est.)", 60.0, 115.0, DEFAULT_FUEL_ASSUMPTIONS.starting_fuel_kg, 1.0
        )
        burn_per_lap_kg = st.slider(
            "Burn per lap (kg/lap, est.)", 1.0, 2.5, DEFAULT_FUEL_ASSUMPTIONS.burn_per_lap_kg, 0.05
        )
        fuel_penalty = st.slider(
            "Weight penalty (s/kg, est.)",
            0.015,
            0.050,
            DEFAULT_FUEL_ASSUMPTIONS.fuel_time_penalty_sec_per_kg,
            0.005,
            format="%.3f",
        )
        fuel_assumptions = FuelAssumptions(
            starting_fuel_kg=start_fuel_kg,
            burn_per_lap_kg=burn_per_lap_kg,
            fuel_time_penalty_sec_per_kg=fuel_penalty,
        )

    if selected_event_name is None or selected_session_code is None:
        st.info("Select an available season, event, and session in the sidebar to begin.")
        return

    source_tag = "openf1" if is_openf1 else "fastf1"
    session_key = (source_tag, season, selected_event_name, selected_session_code)
    if load_clicked or st.session_state.get("active_session_key") != session_key:
        if is_openf1 and selected_openf1_ref is not None:
            try:
                with st.spinner(
                    f"Loading {season} {selected_event_name} ({selected_session_code}) via OpenF1 (cached locally)…"
                ):
                    loaded = cached_openf1_session_data(selected_openf1_ref)
                    st.session_state["loaded_session"] = loaded
                    st.session_state["active_session_key"] = session_key
            except OpenF1LoadError as exc:
                st.error(
                    f"**OpenF1 error ({exc.category})** while loading **{season} {selected_event_name} ({selected_session_code})**.\n\n"
                    f"**Details:** {exc}\n\n"
                    f"**Next step:** {exc.hint}"
                )
                return
            except Exception as exc:
                st.error(
                    f"Unable to load **{season} {selected_event_name} ({selected_session_code})** from OpenF1: {exc}"
                )
                return
        elif not is_openf1:
            try:
                with st.spinner(
                    f"Loading {season} {selected_event_name} ({selected_session_code}) via FastF1 (cached locally)…"
                ):
                    loaded = cached_session(season, selected_event_name, selected_session_code)
                    st.session_state["loaded_session"] = loaded
                    st.session_state["active_session_key"] = session_key
            except FastF1LoadError as exc:
                category_labels = {
                    "auth": "Authentication / Access Error",
                    "network": "Network / Connection Error",
                    "unavailable": "Session Data Unavailable",
                    "unknown": "FastF1 Load Error",
                }
                label = category_labels.get(exc.category, "FastF1 Load Error")
                st.error(
                    f"**{label}** while loading **{season} {selected_event_name} ({selected_session_code})**.\n\n"
                    f"**Details:** {exc}\n\n"
                    f"**Next step:** {exc.hint}"
                )
                return
            except Exception as exc:
                st.error(
                    f"Unable to load **{season} {selected_event_name} ({selected_session_code})** from FastF1.\n\n"
                    f"**Details:** {exc}\n\n"
                    "Check the error details and try another completed event or season."
                )
                return

    loaded: LoadedSession | None = st.session_state.get("loaded_session")
    if loaded is None:
        st.info("Click **Load / Refresh Session** in the sidebar to load session data.")
        return

    # 3. Prepare laps with current estimated fuel assumptions
    prepared_laps, prep_summary = prepare_laps(
        laps=loaded.laps,
        weather_data=loaded.weather_data,
        fuel_assumptions=fuel_assumptions,
        total_laps=loaded.total_laps,
    )

    if prepared_laps.empty:
        st.warning("This session returned no lap records after preprocessing.")
        return

    # Banner showing exact loaded dataset (never mislabel fallback as 2026)
    st.markdown(
        f"### Active Session: **{loaded.season} {loaded.event_name} — {loaded.session_name}**"
        + (f" ({loaded.session_date})" if loaded.session_date else "")
    )
    if loaded.season != PREFERRED_DEMO_SEASON:
        st.caption(
            f"Note: Active data is from the **{loaded.season}** season (not {PREFERRED_DEMO_SEASON})."
        )

    # Driver selector in main top row
    top_col1, top_col2, top_col3 = st.columns([1.2, 1.2, 2.0])
    driver_options = list(loaded.drivers)
    if not driver_options:
        st.warning("No driver codes found in the loaded laps table.")
        return
    with top_col1:
        selected_driver = st.selectbox("Primary Driver", options=driver_options, index=0)
    with top_col2:
        opp_choices = [d for d in driver_options if d != selected_driver] or driver_options
        selected_opponent = st.selectbox("Comparison Opponent", options=opp_choices, index=0)
    with top_col3:
        driver_all_laps = prepared_laps[prepared_laps["Driver"] == selected_driver].copy()
        max_driver_lap = int(driver_all_laps["LapNumber"].dropna().max()) if not driver_all_laps.empty else 1
        ref_lap = st.slider(
            "Race-Wall Snapshot Lap",
            min_value=1,
            max_value=max(1, max_driver_lap),
            value=max(1, min(max_driver_lap, max(1, max_driver_lap // 2))),
            help="Inspect the driver's stint state and simulate pit strategies starting from this lap.",
        )

    # Snapshot card row (race wall)
    snap_df = driver_all_laps[driver_all_laps["LapNumber"] <= ref_lap]
    snap_row = snap_df.iloc[-1] if not snap_df.empty else driver_all_laps.iloc[0]

    snap_compound = str(snap_row.get("Compound", "UNKNOWN")).upper()
    snap_tyre_age = snap_row.get("tyre_age_laps")
    snap_stint = int(snap_row.get("Stint", 1))
    snap_pos = snap_row.get("Position")
    snap_track_temp = snap_row.get("TrackTemp")
    snap_air_temp = snap_row.get("AirTemp")
    snap_est_fuel = snap_row.get("estimated_fuel_kg")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Driver / Position</div>'
            f'<div class="metric-value">{selected_driver} · P{int(snap_pos) if pd.notna(snap_pos) else "—"}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Stint / Compound</div>'
            f'<div class="metric-value">S{snap_stint} {_compound_badge(snap_compound)}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Tyre Age</div>'
            f'<div class="metric-value">{int(snap_tyre_age) if pd.notna(snap_tyre_age) else "—"} laps</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        track_str = f"{snap_track_temp:.1f}°C" if pd.notna(snap_track_temp) else "N/A"
        air_str = f"{snap_air_temp:.1f}°C" if pd.notna(snap_air_temp) else "N/A"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Track / Air Temp</div>'
            f'<div class="metric-value">{track_str} / {air_str}</div></div>',
            unsafe_allow_html=True,
        )
    with c5:
        fuel_str = f"{snap_est_fuel:.1f} kg" if pd.notna(snap_est_fuel) else "N/A"
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Est. Fuel (Not Measured)</div>'
            f'<div class="metric-value">{fuel_str}</div></div>',
            unsafe_allow_html=True,
        )

    # Audit & field availability expander
    with st.expander("Data Quality, Confounders & FastF1 Field Availability"):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Total Laps", prep_summary.total_laps)
        q2.metric("Clean Laps Used", prep_summary.clean_laps)
        q3.metric("Pit In / Out Laps", f"{prep_summary.pit_in_laps} / {prep_summary.pit_out_laps}")
        q4.metric("SC/VSC/Red · Yellow", f"{prep_summary.sc_vsc_red_laps} · {prep_summary.yellow_flag_laps}")
        st.write(f"**Fuel assumption:** {prep_summary.fuel_model_note}")
        st.write(
            f"**Weather alignment:** {prep_summary.weather_aligned_laps} of {prep_summary.total_laps} laps "
            "matched with backward as-of join (no future weather leakage)."
        )
        st.write(
            f"**Lap columns present:** `{', '.join(loaded.field_report.lap_columns_present)}`"
        )
        if loaded.field_report.lap_columns_missing:
            st.write(
                f"**Lap columns missing:** `{', '.join(loaded.field_report.lap_columns_missing)}`"
            )
        for note in loaded.field_report.notes:
            st.info(note)

    # Train models on clean laps (or reuse saved demo model when it matches)
    models: TrainedPaceModels | None = None
    model_error: str | None = None
    model_origin_note = "Trained live on the active session."
    try:
        using_default_fuel = fuel_assumptions == DEFAULT_FUEL_ASSUMPTIONS
        if is_openf1 and using_default_fuel and DEMO_MODEL_PATH.exists():
            saved_models, saved_meta = load_trained_models(DEMO_MODEL_PATH)
            if (
                saved_meta.get("season") == loaded.season
                and saved_meta.get("event_name") == loaded.event_name
                and saved_meta.get("session_code") == loaded.session_code
            ):
                models = saved_models
                model_origin_note = (
                    f"Loaded pre-trained demo artifact `{DEMO_MODEL_PATH.name}` "
                    f"(generated by `python train_demo.py`)."
                )
        if models is None:
            models = train_pace_models(prepared_laps, val_fraction=0.25)
    except Exception as exc:
        model_error = str(exc)

    tab_pace, tab_model, tab_strategy = st.tabs(
        ["📈 Pace & Degradation", "🤖 ML Prediction & Validation", "⚔️ Undercut vs Overcut"]
    )

    # --- TAB 1: Pace & Degradation ---
    with tab_pace:
        st.subheader(f"{selected_driver} — Observed Lap Pace & Stint Degradation")
        show_flagged = st.checkbox(
            "Overlay flagged pit / SC / inaccurate laps",
            value=False,
        )

        clean_drv = driver_all_laps[driver_all_laps["is_clean_lap"]].copy()
        fig_pace = go.Figure()
        for compound, grp in clean_drv.groupby("Compound"):
            fig_pace.add_trace(
                go.Scatter(
                    x=grp["LapNumber"],
                    y=grp["LapTimeSec"],
                    mode="lines+markers",
                    name=f"{compound} (clean)",
                    marker={"color": COMPOUND_COLORS.get(compound, "#8E9AAF"), "size": 7},
                    line={"width": 2},
                    hovertemplate=(
                        "Lap %{x}<br>Time: %{y:.3f}s<br>"
                        f"Compound: {compound}<extra></extra>"
                    ),
                )
            )

        if show_flagged:
            flagged_drv = driver_all_laps[~driver_all_laps["is_clean_lap"] & driver_all_laps["LapTimeSec"].notna()]
            if not flagged_drv.empty:
                fig_pace.add_trace(
                    go.Scatter(
                        x=flagged_drv["LapNumber"],
                        y=flagged_drv["LapTimeSec"],
                        mode="markers",
                        name="Flagged (Pit/SC/Yellow/Outlier)",
                        marker={"color": "#6b7280", "symbol": "x", "size": 7},
                    )
                )

        fig_pace.add_vline(x=ref_lap, line_dash="dash", line_color="#38bdf8", annotation_text=f"Snap L{ref_lap}")
        fig_pace.update_layout(
            template="plotly_dark",
            xaxis_title="Lap Number",
            yaxis_title="Lap Time (s)",
            height=420,
            legend_title="Compound / Status",
        )
        st.plotly_chart(fig_pace, width="stretch")

        st.markdown("#### Fuel-Adjusted Stint Degradation vs Tyre Age (Correlation View)")
        st.caption(
            "Subtracting the *estimated* fuel penalty helps visualize tyre wear trends, "
            "but **correlation is not causation**: track evolution, traffic, and driver pace management also move these lines."
        )
        fig_deg = go.Figure()
        for (stint, compound), grp in clean_drv.groupby(["Stint", "Compound"]):
            fig_deg.add_trace(
                go.Scatter(
                    x=grp["tyre_age_laps"],
                    y=grp["stint_deg_vs_start_sec"],
                    mode="lines+markers",
                    name=f"Stint {stint} ({compound})",
                    marker={"color": COMPOUND_COLORS.get(compound, "#8E9AAF"), "size": 6},
                )
            )
        fig_deg.update_layout(
            template="plotly_dark",
            xaxis_title="Tyre Age (laps)",
            yaxis_title="Fuel-Adj. Pace Delta vs Stint Start (s, est.)",
            height=360,
        )
        st.plotly_chart(fig_deg, width="stretch")

    # --- TAB 2: ML Prediction & Validation ---
    with tab_model:
        st.subheader("Baseline vs Tree-Based Lap-Pace Models")
        st.info(
            "**Beginner guide — Correlation vs Prediction vs Strategy Simulation:**\n"
            "- **Correlation:** Noticing that older tyres tend to have slower lap times.\n"
            "- **Prediction:** Training a model on *earlier laps* to forecast *later unseen laps* "
            "(using a chronological split so adjacent laps don't leak).\n"
            "- **Strategy simulation:** Using predicted laps plus explicit assumptions (pit loss, warm-up, fuel) "
            "to compare hypothetical undercut vs overcut scenarios."
        )

        if model_error or models is None:
            st.error(f"Could not train models on this session: {model_error}")
        else:
            metrics_df = pd.DataFrame(
                [
                    {
                        "Model": models.baseline_metrics.model_name,
                        "Train Laps": models.baseline_metrics.n_train,
                        "Val Laps (Later)": models.baseline_metrics.n_val,
                        "MAE (s)": round(models.baseline_metrics.mae_sec, 3),
                        "RMSE (s)": round(models.baseline_metrics.rmse_sec, 3),
                        "R²": round(models.baseline_metrics.r2, 3) if models.baseline_metrics.r2 is not None else "N/A",
                    },
                    {
                        "Model": models.tree_metrics.model_name,
                        "Train Laps": models.tree_metrics.n_train,
                        "Val Laps (Later)": models.tree_metrics.n_val,
                        "MAE (s)": round(models.tree_metrics.mae_sec, 3),
                        "RMSE (s)": round(models.tree_metrics.rmse_sec, 3),
                        "R²": round(models.tree_metrics.r2, 3) if models.tree_metrics.r2 is not None else "N/A",
                    },
                ]
            )
            st.dataframe(metrics_df, width="stretch", hide_index=True)
            st.caption(
                f"{model_origin_note} Chronological validation split at **Lap {int(models.split_lap_cutoff)}** "
                f"(trains on laps ≤ {int(models.split_lap_cutoff)}, evaluates on laps > {int(models.split_lap_cutoff)}). "
                f"Features used: `{', '.join(models.feature_columns)}`."
            )

            # Held-out actual vs predicted chart
            val_drv = models.validation_frame[models.validation_frame["Driver"] == selected_driver]
            plot_val = val_drv if not val_drv.empty else models.validation_frame
            title_suffix = selected_driver if not val_drv.empty else "All Drivers (selected driver had no held-out laps)"

            fig_val = go.Figure()
            fig_val.add_trace(
                go.Scatter(
                    x=plot_val["LapNumber"],
                    y=plot_val["LapTimeSec"],
                    mode="markers+lines",
                    name="Actual Clean Lap",
                    marker={"color": "#38bdf8", "size": 7},
                )
            )
            fig_val.add_trace(
                go.Scatter(
                    x=plot_val["LapNumber"],
                    y=plot_val["baseline_pred_sec"],
                    mode="lines",
                    name="Ridge Baseline Pred",
                    line={"dash": "dot", "color": "#f59e0b"},
                )
            )
            fig_val.add_trace(
                go.Scatter(
                    x=plot_val["LapNumber"],
                    y=plot_val["tree_pred_sec"],
                    mode="lines+markers",
                    name=f"{models.tree_backend} Pred",
                    line={"color": "#22c55e"},
                )
            )
            fig_val.update_layout(
                template="plotly_dark",
                title=f"Held-Out Later Laps: Actual vs Predicted ({title_suffix})",
                xaxis_title="Lap Number",
                yaxis_title="Lap Time (s)",
                height=380,
            )
            st.plotly_chart(fig_val, width="stretch")

            # Short upcoming stint forecast preview
            last_clean_row = clean_drv[clean_drv["LapNumber"] <= ref_lap]
            seed_lap_sec = (
                float(last_clean_row["LapTimeSec"].iloc[-1])
                if not last_clean_row.empty
                else float(clean_drv["LapTimeSec"].median())
            )
            stint_fc = forecast_stint_pace(
                models=models,
                driver=selected_driver,
                start_lap=ref_lap + 1,
                horizon_laps=8,
                compound=snap_compound,
                starting_tyre_age=float(snap_tyre_age or 1) + 1.0,
                initial_prev_lap_sec=seed_lap_sec,
                fuel_assumptions=fuel_assumptions,
                total_laps=loaded.total_laps or max_driver_lap,
                track_temp=float(snap_track_temp) if pd.notna(snap_track_temp) else None,
                air_temp=float(snap_air_temp) if pd.notna(snap_air_temp) else None,
                use_model="tree",
            )
            st.markdown(f"#### 8-Lap Forecast from Lap {ref_lap + 1} (Stay Out on {snap_compound})")
            st.dataframe(
                stint_fc.assign(
                    Formatted=stint_fc["predicted_lap_sec"].apply(_format_lap_time)
                ),
                width="stretch",
                hide_index=True,
            )

    # --- TAB 3: Undercut vs Overcut Strategy Simulator ---
    with tab_strategy:
        st.subheader("Undercut vs Overcut Scenario Simulator")
        st.warning(
            "These outputs are **conditional scenario estimates**, not guaranteed track position gains. "
            "Assumptions like pit-lane loss, out-lap warm-up, dirty air, and fuel burn are editable below."
        )

        if models is None:
            st.error("Strategy simulation requires trained pace models, which failed on this session.")
        else:
            opp_all_laps = prepared_laps[prepared_laps["Driver"] == selected_opponent]
            opp_snap_df = opp_all_laps[opp_all_laps["LapNumber"] <= ref_lap]
            opp_snap = opp_snap_df.iloc[-1] if not opp_snap_df.empty else opp_all_laps.iloc[0]

            drv_clean_ref = driver_all_laps[
                driver_all_laps["is_clean_lap"] & (driver_all_laps["LapNumber"] <= ref_lap)
            ]
            opp_clean_ref = opp_all_laps[
                opp_all_laps["is_clean_lap"] & (opp_all_laps["LapNumber"] <= ref_lap)
            ]
            drv_last_sec = (
                float(drv_clean_ref["LapTimeSec"].iloc[-1])
                if not drv_clean_ref.empty
                else float(driver_all_laps["LapTimeSec"].median())
            )
            opp_last_sec = (
                float(opp_clean_ref["LapTimeSec"].iloc[-1])
                if not opp_clean_ref.empty
                else float(opp_all_laps["LapTimeSec"].median())
            )

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                horizon_laps = st.slider("Simulation horizon (laps)", 4, 20, DEFAULT_STRATEGY_ASSUMPTIONS.horizon_laps)
                driver_pit_lap = st.slider(
                    f"{selected_driver} pit lap",
                    ref_lap + 1,
                    ref_lap + horizon_laps,
                    min(ref_lap + 2, ref_lap + horizon_laps),
                )
                driver_new_comp = st.selectbox(
                    f"{selected_driver} new compound",
                    options=["HARD", "MEDIUM", "SOFT"],
                    index=0,
                )
            with col_b:
                opponent_pit_lap = st.slider(
                    f"{selected_opponent} pit lap",
                    ref_lap + 1,
                    ref_lap + horizon_laps,
                    min(ref_lap + 4, ref_lap + horizon_laps),
                )
                opponent_new_comp = st.selectbox(
                    f"{selected_opponent} new compound",
                    options=["HARD", "MEDIUM", "SOFT"],
                    index=0,
                )
                initial_gap = st.number_input(
                    f"Current gap: {selected_driver} ahead of {selected_opponent} (s)",
                    value=-1.5,
                    step=0.5,
                    help="Positive = primary driver is ahead; negative = chasing behind opponent.",
                )
            with col_c:
                pit_loss_sec = st.slider(
                    "Pit-lane time loss (s)", 15.0, 30.0, DEFAULT_STRATEGY_ASSUMPTIONS.pit_lane_loss_sec, 0.5
                )
                out_lap_penalty = st.slider(
                    "Out-lap warm-up penalty (s)",
                    0.0,
                    4.0,
                    DEFAULT_STRATEGY_ASSUMPTIONS.out_lap_warmup_penalty_sec,
                    0.2,
                )
                fresh_bonus = st.slider(
                    "Fresh-tyre pace bonus (s/lap seed)",
                    0.0,
                    2.5,
                    DEFAULT_STRATEGY_ASSUMPTIONS.undercut_fresh_tyre_bonus_sec,
                    0.1,
                )
                model_choice = st.radio(
                    "Pace model",
                    options=["tree", "baseline"],
                    format_func=lambda m: f"{models.tree_backend}" if m == "tree" else "Ridge Baseline",
                    horizontal=True,
                )

            strategy_assumptions = StrategyAssumptions(
                pit_lane_loss_sec=pit_loss_sec,
                pit_loss_uncertainty_sec=DEFAULT_STRATEGY_ASSUMPTIONS.pit_loss_uncertainty_sec,
                out_lap_warmup_penalty_sec=out_lap_penalty,
                dirty_air_penalty_sec=0.0,
                undercut_fresh_tyre_bonus_sec=fresh_bonus,
                horizon_laps=horizon_laps,
            )

            scenario = StrategyScenarioInput(
                driver=selected_driver,
                opponent=selected_opponent,
                current_lap=ref_lap,
                total_laps=loaded.total_laps or max_driver_lap,
                horizon_laps=horizon_laps,
                driver_current_compound=snap_compound,
                driver_current_tyre_age=float(snap_tyre_age or 1.0),
                driver_last_lap_sec=drv_last_sec,
                driver_new_compound=driver_new_comp,
                opponent_current_compound=str(opp_snap.get("Compound", "UNKNOWN")).upper(),
                opponent_current_tyre_age=float(opp_snap.get("tyre_age_laps") or 1.0),
                opponent_last_lap_sec=opp_last_sec,
                opponent_new_compound=opponent_new_comp,
                initial_gap_sec=float(initial_gap),
                driver_pit_lap=driver_pit_lap,
                opponent_pit_lap=opponent_pit_lap,
                track_temp=float(snap_track_temp) if pd.notna(snap_track_temp) else None,
                air_temp=float(snap_air_temp) if pd.notna(snap_air_temp) else None,
                use_model=model_choice,
            )

            result = compare_undercut_overcut(
                models=models,
                scenario=scenario,
                strategy_assumptions=strategy_assumptions,
                fuel_assumptions=fuel_assumptions,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Scenario", result.scenario_label)
            m2.metric(
                f"Projected Final Gap ({selected_driver} − {selected_opponent})",
                f"{result.final_gap_sec:+.2f}s",
                delta=f"{result.net_gap_change_sec:+.2f}s net",
            )
            m3.metric("Estimated Uncertainty (±)", f"±{result.uncertainty_band_sec:.2f}s")
            st.info(result.estimated_outcome)

            comp_df = result.comparison
            fig_gap = go.Figure()
            fig_gap.add_trace(
                go.Scatter(
                    x=comp_df["LapNumber"],
                    y=comp_df["gap_sec"] + result.uncertainty_band_sec,
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_gap.add_trace(
                go.Scatter(
                    x=comp_df["LapNumber"],
                    y=comp_df["gap_sec"] - result.uncertainty_band_sec,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(56, 189, 248, 0.16)",
                    name="Uncertainty Band (±)",
                )
            )
            fig_gap.add_trace(
                go.Scatter(
                    x=comp_df["LapNumber"],
                    y=comp_df["gap_sec"],
                    mode="lines+markers",
                    name=f"Gap ({selected_driver} ahead > 0)",
                    line={"color": "#38bdf8", "width": 3},
                )
            )
            fig_gap.add_hline(y=0.0, line_dash="dash", line_color="#ef4444", annotation_text="Track Position Crossover")
            fig_gap.update_layout(
                template="plotly_dark",
                title=f"Projected Gap: {result.scenario_label}",
                xaxis_title="Lap Number",
                yaxis_title=f"Gap (s) — Positive = {selected_driver} Ahead",
                height=380,
            )
            st.plotly_chart(fig_gap, width="stretch")

            st.dataframe(comp_df, width="stretch", hide_index=True)

            with st.expander("Assumptions & Caveats"):
                for caveat in result.caveats:
                    st.write(f"- {caveat}")

    st.divider()
    st.caption(
        "Data attribution: Primary historical race data (2023–2026) from "
        "[OpenF1](https://openf1.org/) (`https://api.openf1.org/v1`), licensed under "
        "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for educational "
        "and non-commercial use. Optional fallback source: FastF1. Unofficial fan/educational "
        "project — not affiliated with, endorsed, or sponsored by Formula 1 or the FIA."
    )


if __name__ == "__main__":
    main()
