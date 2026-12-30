"""Undercut vs overcut scenario simulator.

Important disclaimer:
This module runs a *simplified, scenario-based comparison* of cumulative race
time under explicit user-adjustable assumptions. It does NOT simulate the full
FIA race rules, tyre-allocation constraints, traffic/dirty-air physics, safety
car timing, or team pit-wall strategy models. Outputs should always be read as
conditional estimates with uncertainty bands, never guaranteed position gains.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import DEFAULT_FUEL_ASSUMPTIONS, FuelAssumptions, StrategyAssumptions
from src.modeling import TrainedPaceModels, forecast_stint_pace


@dataclass(frozen=True)
class StrategyScenarioInput:
    """Inputs defining a head-to-head undercut vs overcut comparison."""

    driver: str
    opponent: str
    current_lap: int
    total_laps: int
    horizon_laps: int
    driver_current_compound: str
    driver_current_tyre_age: float
    driver_last_lap_sec: float
    driver_new_compound: str
    opponent_current_compound: str
    opponent_current_tyre_age: float
    opponent_last_lap_sec: float
    opponent_new_compound: str
    initial_gap_sec: float  # positive = driver is ahead of opponent
    driver_pit_lap: int
    opponent_pit_lap: int
    track_temp: float | None = None
    air_temp: float | None = None
    use_model: str = "tree"


@dataclass(frozen=True)
class StrategyComparisonResult:
    """Cumulative race-time and gap comparison across the forecast horizon."""

    scenario_label: str
    driver_schedule: pd.DataFrame
    opponent_schedule: pd.DataFrame
    comparison: pd.DataFrame
    final_gap_sec: float
    net_gap_change_sec: float
    uncertainty_band_sec: float
    estimated_outcome: str
    caveats: tuple[str, ...]


def simulate_driver_timeline(
    models: TrainedPaceModels,
    driver: str,
    start_lap: int,
    horizon_laps: int,
    current_compound: str,
    current_tyre_age: float,
    last_clean_lap_sec: float,
    pit_lap: int,
    new_compound: str,
    fuel_assumptions: FuelAssumptions,
    strategy_assumptions: StrategyAssumptions,
    total_laps: int,
    track_temp: float | None = None,
    air_temp: float | None = None,
    use_model: str = "tree",
) -> pd.DataFrame:
    """Simulate a driver's lap-by-lap race time over ``horizon_laps``."""
    if horizon_laps < 1:
        raise ValueError("horizon_laps must be >= 1.")

    end_lap = start_lap + horizon_laps - 1
    pre_pit_laps = max(0, min(end_lap, pit_lap) - start_lap + 1) if pit_lap >= start_lap else 0
    post_pit_laps = max(0, horizon_laps - pre_pit_laps)

    frames: list[pd.DataFrame] = []
    next_lap = start_lap
    last_lap_ref = float(last_clean_lap_sec)

    # Stint before and including the pit-in lap
    if pre_pit_laps > 0:
        stint1 = forecast_stint_pace(
            models=models,
            driver=driver,
            start_lap=next_lap,
            horizon_laps=pre_pit_laps,
            compound=current_compound,
            starting_tyre_age=current_tyre_age,
            initial_prev_lap_sec=last_lap_ref,
            fuel_assumptions=fuel_assumptions,
            total_laps=total_laps,
            track_temp=track_temp,
            air_temp=air_temp,
            use_model=use_model,
        )
        stint1["event"] = ""
        stint1["pit_loss_sec"] = 0.0
        stint1["out_lap_penalty_sec"] = 0.0
        if start_lap <= pit_lap <= end_lap:
            stint1.loc[stint1["LapNumber"] == pit_lap, "event"] = "PIT IN"
            stint1.loc[stint1["LapNumber"] == pit_lap, "pit_loss_sec"] = (
                strategy_assumptions.pit_lane_loss_sec
            )
        frames.append(stint1)
        last_lap_ref = float(stint1["predicted_lap_sec"].iloc[-1])
        next_lap = int(stint1["LapNumber"].iloc[-1]) + 1

    # Fresh-tire stint after the pit stop
    if post_pit_laps > 0:
        # Approximate fresh-compound baseline pace using previous clean lap minus
        # any user-configured fresh-tyre bonus
        fresh_seed_lap = max(1.0, last_lap_ref - strategy_assumptions.undercut_fresh_tyre_bonus_sec)
        stint2 = forecast_stint_pace(
            models=models,
            driver=driver,
            start_lap=next_lap,
            horizon_laps=post_pit_laps,
            compound=new_compound,
            starting_tyre_age=1.0,
            initial_prev_lap_sec=fresh_seed_lap,
            fuel_assumptions=fuel_assumptions,
            total_laps=total_laps,
            track_temp=track_temp,
            air_temp=air_temp,
            use_model=use_model,
        )
        stint2["event"] = ""
        stint2["pit_loss_sec"] = 0.0
        stint2["out_lap_penalty_sec"] = 0.0
        if pit_lap >= start_lap - 1:
            stint2.loc[stint2.index[0], "event"] = "OUT LAP"
            stint2.loc[stint2.index[0], "out_lap_penalty_sec"] = (
                strategy_assumptions.out_lap_warmup_penalty_sec
            )
        frames.append(stint2)

    timeline = pd.concat(frames, ignore_index=True)
    timeline["effective_lap_sec"] = (
        timeline["predicted_lap_sec"]
        + timeline["pit_loss_sec"]
        + timeline["out_lap_penalty_sec"]
        + strategy_assumptions.dirty_air_penalty_sec
    )
    timeline["cumulative_time_sec"] = timeline["effective_lap_sec"].cumsum()
    return timeline


def compare_undercut_overcut(
    models: TrainedPaceModels,
    scenario: StrategyScenarioInput,
    strategy_assumptions: StrategyAssumptions,
    fuel_assumptions: FuelAssumptions = DEFAULT_FUEL_ASSUMPTIONS,
) -> StrategyComparisonResult:
    """Compare cumulative time and gap between driver and opponent strategies.

    Sign convention:
    - ``gap_sec = initial_gap_sec + (opponent_cum_time - driver_cum_time)``
    - Positive ``gap_sec`` means **driver is ahead**; negative means **behind**.
    """
    if scenario.driver_pit_lap < scenario.opponent_pit_lap:
        label = (
            f"Undercut (pit L{scenario.driver_pit_lap} vs opponent L{scenario.opponent_pit_lap})"
        )
    elif scenario.driver_pit_lap > scenario.opponent_pit_lap:
        label = (
            f"Overcut (pit L{scenario.driver_pit_lap} vs opponent L{scenario.opponent_pit_lap})"
        )
    else:
        label = f"Same-Lap Pit (both pit L{scenario.driver_pit_lap})"

    driver_df = simulate_driver_timeline(
        models=models,
        driver=scenario.driver,
        start_lap=scenario.current_lap + 1,
        horizon_laps=scenario.horizon_laps,
        current_compound=scenario.driver_current_compound,
        current_tyre_age=scenario.driver_current_tyre_age + 1.0,
        last_clean_lap_sec=scenario.driver_last_lap_sec,
        pit_lap=scenario.driver_pit_lap,
        new_compound=scenario.driver_new_compound,
        fuel_assumptions=fuel_assumptions,
        strategy_assumptions=strategy_assumptions,
        total_laps=scenario.total_laps,
        track_temp=scenario.track_temp,
        air_temp=scenario.air_temp,
        use_model=scenario.use_model,
    )

    opponent_df = simulate_driver_timeline(
        models=models,
        driver=scenario.opponent,
        start_lap=scenario.current_lap + 1,
        horizon_laps=scenario.horizon_laps,
        current_compound=scenario.opponent_current_compound,
        current_tyre_age=scenario.opponent_current_tyre_age + 1.0,
        last_clean_lap_sec=scenario.opponent_last_lap_sec,
        pit_lap=scenario.opponent_pit_lap,
        new_compound=scenario.opponent_new_compound,
        fuel_assumptions=fuel_assumptions,
        strategy_assumptions=strategy_assumptions,
        total_laps=scenario.total_laps,
        track_temp=scenario.track_temp,
        air_temp=scenario.air_temp,
        use_model=scenario.use_model,
    )

    comparison = pd.DataFrame(
        {
            "LapNumber": driver_df["LapNumber"],
            "driver_compound": driver_df["Compound"],
            "driver_lap_sec": driver_df["effective_lap_sec"],
            "driver_event": driver_df["event"],
            "driver_cum_sec": driver_df["cumulative_time_sec"],
            "opponent_compound": opponent_df["Compound"],
            "opponent_lap_sec": opponent_df["effective_lap_sec"],
            "opponent_event": opponent_df["event"],
            "opponent_cum_sec": opponent_df["cumulative_time_sec"],
        }
    )
    comparison["gap_sec"] = (
        scenario.initial_gap_sec
        + comparison["opponent_cum_sec"]
        - comparison["driver_cum_sec"]
    )

    final_gap = float(comparison["gap_sec"].iloc[-1])
    net_change = final_gap - float(scenario.initial_gap_sec)

    # Combine pit-loss uncertainty with per-lap model MAE scaled by sqrt(horizon)
    model_mae = (
        models.tree_metrics.mae_sec
        if scenario.use_model == "tree"
        else models.baseline_metrics.mae_sec
    )
    uncertainty = float(
        (strategy_assumptions.pit_loss_uncertainty_sec ** 2
         + (model_mae ** 2) * scenario.horizon_laps) ** 0.5
    )

    if final_gap > uncertainty:
        outcome = (
            f"Scenario favors {scenario.driver} ahead by ~{final_gap:.2f}s "
            f"(±{uncertainty:.2f}s estimated uncertainty)."
        )
    elif final_gap < -uncertainty:
        outcome = (
            f"Scenario favors {scenario.opponent} ahead by ~{abs(final_gap):.2f}s "
            f"(±{uncertainty:.2f}s estimated uncertainty)."
        )
    else:
        outcome = (
            f"Too close to call: estimated gap {final_gap:+.2f}s sits inside the "
            f"±{uncertainty:.2f}s uncertainty band."
        )

    caveats = (
        "Scenario-based estimate only—does NOT guarantee a track position gain.",
        "Assumes constant pit-lane loss, fixed out-lap warm-up penalty, and no Safety Car/VSC.",
        "Fuel mass is an estimated linear burn model, not measured FastF1 telemetry.",
        "Autoregressive lap predictions accumulate error over longer horizons.",
    )

    return StrategyComparisonResult(
        scenario_label=label,
        driver_schedule=driver_df,
        opponent_schedule=opponent_df,
        comparison=comparison,
        final_gap_sec=final_gap,
        net_gap_change_sec=net_change,
        uncertainty_band_sec=uncertainty,
        estimated_outcome=outcome,
        caveats=caveats,
    )
