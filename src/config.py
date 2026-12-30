"""Configuration defaults for the F1 Pit-Stop Window Optimizer.

All fuel-load and pit-strategy parameters are explicit, configurable
estimates—not measured FastF1 telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".fastf1_cache"

# Selectable seasons in the dashboard (inclusive)
MIN_SEASON = 2020
MAX_SEASON = 2026
AVAILABLE_SEASONS: list[int] = list(range(MIN_SEASON, MAX_SEASON + 1))
PREFERRED_DEMO_SEASON = 2026

# Random seed for reproducible modeling
RANDOM_SEED = 42

# Typical race fuel assumptions (ESTIMATED, never measured by FastF1)
@dataclass(frozen=True)
class FuelAssumptions:
    """Assumed fuel-load model used when direct telemetry is unavailable."""

    starting_fuel_kg: float = 105.0
    burn_per_lap_kg: float = 1.75
    fuel_time_penalty_sec_per_kg: float = 0.03

    def estimated_fuel_kg(self, lap_number: float) -> float:
        """Estimate remaining fuel mass (kg) at the start of a lap."""
        burned = max(0.0, float(lap_number) - 1.0) * self.burn_per_lap_kg
        return max(0.0, self.starting_fuel_kg - burned)

    def fuel_penalty_sec(self, lap_number: float) -> float:
        """Estimate lap-time penalty (s) attributable to remaining fuel mass."""
        return self.estimated_fuel_kg(lap_number) * self.fuel_time_penalty_sec_per_kg


DEFAULT_FUEL_ASSUMPTIONS = FuelAssumptions()

# Strategy simulation defaults (configurable in the dashboard)
@dataclass(frozen=True)
class StrategyAssumptions:
    """Explicit assumptions for undercut vs overcut scenario comparisons."""

    pit_lane_loss_sec: float = 22.0
    pit_loss_uncertainty_sec: float = 1.5
    out_lap_warmup_penalty_sec: float = 1.2
    dirty_air_penalty_sec: float = 0.0
    undercut_fresh_tyre_bonus_sec: float = 0.0
    horizon_laps: int = 12


DEFAULT_STRATEGY_ASSUMPTIONS = StrategyAssumptions()

# FastF1 track status codes (from official FastF1 / live timing feed)
# "1" = All clear, "2" = Yellow, "4" = Safety Car, "5" = Red Flag,
# "6" = VSC Deployed, "7" = VSC Ending
TRACK_STATUS_LABELS: dict[str, str] = {
    "1": "Track Clear",
    "2": "Yellow Flag",
    "3": "Unknown/3",
    "4": "Safety Car",
    "5": "Red Flag",
    "6": "VSC Deployed",
    "7": "VSC Ending",
}

COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#E10600",
    "MEDIUM": "#FFD12E",
    "HARD": "#F0F0F0",
    "INTERMEDIATE": "#39B54A",
    "WET": "#0067AD",
    "UNKNOWN": "#8E9AAF",
}
