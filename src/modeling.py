"""Lap-pace prediction models: transparent baseline + tree-based model.

Important methodological notes:
- Validation uses a **chronological split** (earlier laps train, later laps
  test) rather than a random row split, so adjacent laps do not leak across
  train and test sets.
- The tree-based model prefers LightGBM or XGBoost if installed and working;
  otherwise it falls back cleanly to scikit-learn's
  ``HistGradientBoostingRegressor`` and records which backend was used.
- Model outputs predict *observed lap pace* from correlations with tire age,
  compound, track temperature, estimated fuel load, and prior lap pace. They
  do not prove causal tire degradation in isolation from track evolution,
  traffic, or driver push/management.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED

NUMERIC_FEATURES: tuple[str, ...] = (
    "tyre_age_laps",
    "estimated_fuel_kg",
    "race_progress",
    "prev_lap_sec",
    "rolling3_prev_lap_sec",
    "TrackTemp",
    "AirTemp",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("Compound", "Driver")
TARGET_COL = "LapTimeSec"


@dataclass(frozen=True)
class ModelMetrics:
    """Validation metrics for a regression model on held-out laps."""

    model_name: str
    mae_sec: float
    rmse_sec: float
    r2: float | None
    n_train: int
    n_val: int


@dataclass(frozen=True)
class TrainedPaceModels:
    """Container holding baseline + tree-based models and validation results."""

    baseline_pipeline: Pipeline
    tree_pipeline: Pipeline
    tree_backend: str
    feature_columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    baseline_metrics: ModelMetrics
    tree_metrics: ModelMetrics
    split_lap_cutoff: float
    validation_frame: pd.DataFrame


def _select_available_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical features that have at least some data."""
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns and df[c].notna().any()]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns and df[c].notna().any()]
    return num_cols, cat_cols


def _build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], scale_numeric: bool
) -> ColumnTransformer:
    """Create a scikit-learn preprocessing transformer with imputation."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _create_tree_estimator(random_seed: int = RANDOM_SEED) -> tuple[Any, str]:
    """Use LightGBM, then XGBoost, else sklearn HistGradientBoostingRegressor."""
    try:
        import lightgbm as lgb  # type: ignore[import-not-found]

        return (
            lgb.LGBMRegressor(
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=10,
                random_state=random_seed,
                verbose=-1,
            ),
            "LightGBM",
        )
    except Exception:
        pass

    try:
        import xgboost as xgb  # type: ignore[import-not-found]

        return (
            xgb.XGBRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                random_state=random_seed,
                verbosity=0,
            ),
            "XGBoost",
        )
    except Exception:
        pass

    from sklearn.ensemble import HistGradientBoostingRegressor

    return (
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=10,
            random_state=random_seed,
        ),
        "scikit-learn HistGradientBoostingRegressor (fallback)",
    )


def chronological_lap_split(
    df: pd.DataFrame, val_fraction: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Split laps chronologically by ``LapNumber`` to avoid adjacent-lap leakage."""
    if df.empty or "LapNumber" not in df.columns:
        raise ValueError("Cannot split empty data or data without 'LapNumber'.")
    if not 0.05 <= val_fraction <= 0.5:
        raise ValueError("val_fraction must be between 0.05 and 0.5.")

    unique_laps = np.sort(df["LapNumber"].dropna().unique())
    if len(unique_laps) < 4:
        raise ValueError(
            f"Need at least 4 distinct lap numbers for a chronological split, got {len(unique_laps)}."
        )

    cut_idx = max(1, min(len(unique_laps) - 1, int(np.floor(len(unique_laps) * (1.0 - val_fraction)))))
    cutoff_lap = float(unique_laps[cut_idx - 1])

    train_df = df[df["LapNumber"] <= cutoff_lap].copy()
    val_df = df[df["LapNumber"] > cutoff_lap].copy()

    if train_df.empty or val_df.empty:
        raise ValueError("Chronological split produced an empty train or validation set.")

    return train_df, val_df, cutoff_lap


def _compute_metrics(
    name: str, y_true: np.ndarray, y_pred: np.ndarray, n_train: int, n_val: int
) -> ModelMetrics:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.std(y_true) > 0 else None
    return ModelMetrics(
        model_name=name,
        mae_sec=mae,
        rmse_sec=rmse,
        r2=r2,
        n_train=n_train,
        n_val=n_val,
    )


def train_pace_models(
    prepared_laps: pd.DataFrame,
    val_fraction: float = 0.25,
    random_seed: int = RANDOM_SEED,
) -> TrainedPaceModels:
    """Train a transparent Ridge baseline and a tree-based model.

    Trains only on ``is_clean_lap`` rows that have valid target lap times and
    at least one prior clean lap (so ``prev_lap_sec`` is available and there is
    no leakage).
    """
    if prepared_laps is None or prepared_laps.empty:
        raise ValueError("Prepared lap DataFrame is empty.")

    model_df = prepared_laps.copy()
    if "is_clean_lap" in model_df.columns:
        model_df = model_df[model_df["is_clean_lap"]].copy()
    model_df = model_df.dropna(subset=[TARGET_COL, "LapNumber"])

    # Require prior lap pace when available to keep predictions grounded in real timing
    if "prev_lap_sec" in model_df.columns and model_df["prev_lap_sec"].notna().sum() >= 25:
        model_df = model_df.dropna(subset=["prev_lap_sec"])

    if len(model_df) < 25:
        raise ValueError(
            f"Not enough clean laps to train models (found {len(model_df)}, need at least 25)."
        )

    num_cols, cat_cols = _select_available_features(model_df)
    feature_cols = num_cols + cat_cols
    if not feature_cols:
        raise ValueError("No usable input features found in prepared lap data.")

    train_df, val_df, cutoff_lap = chronological_lap_split(model_df, val_fraction=val_fraction)

    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    X_val = val_df[feature_cols]
    y_val = val_df[TARGET_COL].to_numpy(dtype=float)

    baseline_pipeline = Pipeline(
        [
            ("prep", _build_preprocessor(num_cols, cat_cols, scale_numeric=True)),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    baseline_pipeline.fit(X_train, y_train)
    baseline_val_pred = baseline_pipeline.predict(X_val)
    baseline_metrics = _compute_metrics(
        "Ridge Regression (Baseline)", y_val, baseline_val_pred, len(train_df), len(val_df)
    )

    tree_est, tree_backend = _create_tree_estimator(random_seed=random_seed)
    tree_pipeline = Pipeline(
        [
            ("prep", _build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
            ("model", tree_est),
        ]
    )
    tree_pipeline.fit(X_train, y_train)
    tree_val_pred = tree_pipeline.predict(X_val)
    tree_metrics = _compute_metrics(
        tree_backend, y_val, tree_val_pred, len(train_df), len(val_df)
    )

    val_frame = val_df[
        [c for c in ("Driver", "LapNumber", "Stint", "Compound", "tyre_age_laps", TARGET_COL) if c in val_df.columns]
    ].copy()
    val_frame["baseline_pred_sec"] = baseline_val_pred
    val_frame["tree_pred_sec"] = tree_val_pred
    val_frame["baseline_err_sec"] = val_frame["baseline_pred_sec"] - val_frame[TARGET_COL]
    val_frame["tree_err_sec"] = val_frame["tree_pred_sec"] - val_frame[TARGET_COL]

    return TrainedPaceModels(
        baseline_pipeline=baseline_pipeline,
        tree_pipeline=tree_pipeline,
        tree_backend=tree_backend,
        feature_columns=tuple(feature_cols),
        numeric_features=tuple(num_cols),
        categorical_features=tuple(cat_cols),
        baseline_metrics=baseline_metrics,
        tree_metrics=tree_metrics,
        split_lap_cutoff=cutoff_lap,
        validation_frame=val_frame,
    )


def forecast_stint_pace(
    models: TrainedPaceModels,
    driver: str,
    start_lap: int,
    horizon_laps: int,
    compound: str,
    starting_tyre_age: float,
    initial_prev_lap_sec: float,
    fuel_assumptions: Any,
    total_laps: int,
    track_temp: float | None = None,
    air_temp: float | None = None,
    use_model: str = "tree",
) -> pd.DataFrame:
    """Autoregressively forecast lap pace for upcoming laps in a single stint.

    Each forecasted lap updates ``prev_lap_sec`` and ``rolling3_prev_lap_sec``
    using the prior step's predicted lap time so no future information is used.
    """
    if horizon_laps < 1:
        raise ValueError("horizon_laps must be >= 1.")
    if total_laps < 1:
        raise ValueError("total_laps must be >= 1.")

    pipeline = models.tree_pipeline if use_model == "tree" else models.baseline_pipeline
    recent_laps: list[float] = [float(initial_prev_lap_sec)]
    rows: list[dict[str, Any]] = []

    for step in range(horizon_laps):
        lap_num = int(start_lap + step)
        tyre_age = float(starting_tyre_age + step)
        est_fuel = float(fuel_assumptions.estimated_fuel_kg(lap_num))
        progress = min(1.0, max(0.0, lap_num / float(total_laps)))
        prev_lap = recent_laps[-1]
        rolling3 = float(np.mean(recent_laps[-3:]))

        feature_row: dict[str, Any] = {
            "tyre_age_laps": tyre_age,
            "estimated_fuel_kg": est_fuel,
            "race_progress": progress,
            "prev_lap_sec": prev_lap,
            "rolling3_prev_lap_sec": rolling3,
            "TrackTemp": track_temp if track_temp is not None else np.nan,
            "AirTemp": air_temp if air_temp is not None else np.nan,
            "Compound": str(compound).upper(),
            "Driver": str(driver),
        }
        X_step = pd.DataFrame([{col: feature_row.get(col, np.nan) for col in models.feature_columns}])
        pred_sec = float(pipeline.predict(X_step)[0])

        rows.append(
            {
                "LapNumber": lap_num,
                "Compound": str(compound).upper(),
                "tyre_age_laps": tyre_age,
                "estimated_fuel_kg": est_fuel,
                "predicted_lap_sec": pred_sec,
            }
        )
        recent_laps.append(pred_sec)

    return pd.DataFrame(rows)


def save_trained_models(
    models: TrainedPaceModels,
    path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist trained baseline + tree models and metadata using ``joblib``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"models": models, "metadata": dict(metadata or {})}
    joblib.dump(payload, target)
    return target


def load_trained_models(path: Path | str) -> tuple[TrainedPaceModels, dict[str, Any]]:
    """Load a previously saved ``TrainedPaceModels`` artifact and its metadata."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Saved model file not found: {source}")
    payload = joblib.load(source)
    if not isinstance(payload, dict) or "models" not in payload:
        raise ValueError(f"Invalid model artifact format in {source}.")
    models = payload["models"]
    metadata = payload.get("metadata") or {}
    if not isinstance(models, TrainedPaceModels):
        raise ValueError(f"Unexpected model object type in {source}: {type(models).__name__}")
    return models, dict(metadata)
