# F1 Pit-Stop Window Optimizer

An end-to-end, beginner-friendly Formula 1 analytics and applied-ML project built with the **public OpenF1 API** (no F1TV credentials required), **scikit-learn**, **Plotly**, and **Streamlit**. **FastF1** is kept as an optional secondary data source.

The dashboard lets you:
1. Load real public **2023–2026** F1 session data (defaulting to **2026**) with zero authentication via OpenF1.
2. Explore lap-by-lap pace and fuel-adjusted stint degradation trends.
3. Train or reuse a saved **Ridge Regression baseline** vs **tree-based gradient boosting model** (`HistGradientBoostingRegressor` fallback when LightGBM/XGBoost are not installed) evaluated on a **chronological held-out split** (no adjacent-lap leakage).
4. Run editable **undercut vs overcut** strategy scenarios with explicit pit-lane loss, out-lap warm-up, fresh-tyre bonus, and **estimated** fuel-load assumptions.

---

## Primary Data Source, Attribution & Terms

- **Primary source:** [OpenF1](https://openf1.org/) public REST API (`https://api.openf1.org/v1`)
  - Endpoints used: `/v1/sessions`, `/v1/drivers`, `/v1/laps`, `/v1/stints`, `/v1/weather`, `/v1/pit`
  - **Authentication:** Historical data (**2023 onwards**, including **2026**) is free and requires **no credentials**.
  - **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**). Permitted for educational, research, and non-commercial fan/portfolio projects with attribution. Commercial use requires contacting the OpenF1 maintainers.
  - **Redistribution:** Raw downloaded JSON datasets are **not** committed to git; responses are cached locally in `.openf1_cache/` (gitignored) to respect rate limits and keep the repository compliant.
  - **Rate limits:** Repeated unauthenticated requests can trigger HTTP `429` throttling. `src/openf1_loader.py` caches every response locally and retries with backoff.
  - **Disclaimer:** OpenF1 is an unofficial, community-driven project and is not affiliated with, endorsed, or sponsored by Formula 1, the FIA, or Formula One Licensing B.V.
- **Optional secondary source:** **FastF1** (`fastf1 3.10.0`). Older archives (**2022 and earlier**) load unauthenticated; newer seasons (**2023–2026**) require an F1TV subscription account (`python -m fastf1 auth f1tv --authenticate` or local `F1_USERNAME`/`F1_PASSWORD` env vars).

### Field Mapping (OpenF1 → Project Schema)
| Canonical Field | OpenF1 Source Field | Notes |
| --- | --- | --- |
| `Driver` | `drivers.name_acronym` | Joined on `driver_number` |
| `Team` | `drivers.team_name` | Joined on `driver_number` |
| `LapNumber` | `laps.lap_number` | Integer lap number |
| `LapTime` | `laps.lap_duration` | Converted to timedelta (seconds) |
| `LapStartTime` | `laps.date_start` | Elapsed time from session origin for backward as-of weather join |
| `Stint` / `Compound` | `stints.stint_number` / `stints.compound` | Matched where `lap_start <= lap_number <= lap_end` |
| `TyreLife` | `stints.tyre_age_at_start` + lap offset + 1 | 1-indexed tyre age in laps |
| `PitOutTime` | `laps.is_pit_out_lap` | Flagged as pit-out lap when `True` |
| `PitInTime` | `pit.lap_number` (or stint transition) | Flagged when present |
| `TrackTemp` / `AirTemp` | `weather.track_temperature` / `weather.air_temperature` | Aligned via `pd.merge_asof(..., direction="backward")` |
| `estimated_fuel_kg` | **NOT in OpenF1** | Explicit configurable linear **estimate** only |
| `Position`, `TrackStatus`, `IsAccurate` | Not in base OpenF1 join | Documented as unavailable; pit & pace-outlier flags still apply |

---

## Project Structure

```text
F1-Pit-stop-window-optimizer/
├── app.py                     # Streamlit race-wall dashboard (OpenF1 primary, FastF1 optional)
├── train_demo.py              # End-to-end public-data demo trainer (no F1TV credentials)
├── requirements.txt           # Core dependencies
├── .gitignore                 # Excludes .venv, .openf1_cache, .fastf1_cache, .models, secrets
├── src/
│   ├── config.py              # Constants, 2020–2026 range, default fuel/strategy assumptions
│   ├── openf1_loader.py       # OpenF1 REST adapter, disk cache, retry/429 handling, schema mapper
│   ├── data_loader.py         # Optional FastF1 loader with structured error handling & 2025–2020 fallback
│   ├── preprocessing.py       # Lap cleaning, confounders, backward as-of weather join, fuel estimate
│   ├── modeling.py            # Ridge baseline + tree model, chronological split, joblib save/load
│   └── strategy.py            # Undercut vs overcut scenario simulator
└── tests/
    ├── test_openf1_loader.py  # Mocked OpenF1 mapping, caching, 429, network, and pre-2023 checks
    ├── test_data_loader.py    # FastF1 error classification and 2026 -> 2025..2020 fallback order
    ├── test_preprocessing.py  # Pit/SC/yellow flags, weather alignment, leak-free lag checks
    ├── test_modeling.py       # Chronological split, stint forecasting, joblib save/load round-trip
    └── test_strategy.py       # Strategy gap math, events, and uncertainty band checks
```

---

## Setup & Run Instructions

### 1. Create virtual environment and install dependencies

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the End-to-End Public 2026 Demo Trainer (No Credentials)

Downloads and caches the latest completed **2026** Race session from OpenF1, prepares features, trains the baseline and tree models on a chronological split, saves `.models/demo_pace_models.joblib`, and runs a sample undercut/overcut comparison:

```powershell
python train_demo.py
```

### 3. Launch the Streamlit Dashboard

```powershell
streamlit run app.py
```

When using the default **OpenF1 Public API** source and default fuel assumptions, the dashboard automatically loads `.models/demo_pace_models.joblib` if it matches the active session (and retrains live whenever you change assumptions or sessions).

### 4. Run Unit Tests

```powershell
pytest -v
```

---

## Deploy as a Shareable Website (Streamlit Community Cloud)

Visitors do **not** need Python installed. You can deploy directly from GitHub on the free **Streamlit Community Cloud** tier:

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** (or **New app**) and select **Deploy a public app from GitHub**.
3. Enter these exact settings:
   - **Repository:** `shashankk-30/F1-Pit-stop-window-optimizer`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!** (No secrets or F1TV credentials are required for the default **OpenF1 Public API** source.)

### What happens on first cloud load
- The repository intentionally excludes `.openf1_cache/` and `.models/` to keep git clean and respect OpenF1's terms.
- On cold start, Streamlit automatically fetches the latest completed **2026** Race session from `https://api.openf1.org/v1`, prepares features, trains the baseline + tree models in memory, and caches the result for subsequent visitors.
- Dark theme and headless server settings are preconfigured in `.streamlit/config.toml`.
- *(Optional)* Only if you want visitors to use the secondary **FastF1** source for **2023–2026** seasons, configure `F1_USERNAME` and `F1_PASSWORD` in Streamlit Cloud → **App settings → Secrets** (never commit credentials to GitHub).

---

## Verified Real-Data Results

### Primary Public Demo: OpenF1 — `2026 United Arab Emirates — Yas Marina — Race` (`2026-12-06`)
Ran end-to-end with **zero credentials** via `python train_demo.py`:
- **Session:** `session_key=11436`, `22` drivers, `58` race laps.
- **Weather:** Available (`1157 / 1157` laps aligned via backward as-of join). Sensor dropouts (`TrackTemp <= 0.0°C` / `AirTemp <= -10.0°C`) are sanitized to `NaN` and forward-filled strictly chronologically before the as-of join.
- **Fuel telemetry:** Unavailable (`estimated` linear burn model only: `105.0 kg` start, `1.75 kg/lap`, `0.030 s/kg`).
- **Preprocessing audit:** `1157` total laps → `1029` clean laps (`37` pit-in, `36` pit-out, `22` lap-1, `0` yellow-flag, `32` pace outliers).
- **Chronological within-race validation split (cutoff Lap `44`):** `714` training laps (≤ 44), `259` held-out validation laps (> 44).

| Model | MAE (s) | RMSE (s) | R² | Train Laps | Val Laps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge Regression (Baseline) | `0.784` | `0.872` | `0.341` | `714` | `259` |
| `HistGradientBoostingRegressor` (fallback) | `0.498` | `0.715` | `0.558` | `714` | `259` |

*(Data-quality bug fixed during acceptance pass: OpenF1's raw Yas Marina weather stream contained a bogus `TrackTemp = 0.0°C` dropout near laps 56–58 while `AirTemp` was `25.5°C`. Before filtering invalid zeros, Ridge had `MAE = 1.502 s`, `RMSE = 3.063 s`, `R² = -7.121` because that single dropout added `+11.37 s` to late-race linear predictions.)*

- **Sample strategy comparison (`ALB` vs `ALO`, snapshot Lap `36`, initial gap `-1.50 s`, pit L38 vs L40, `HARD`):**
  - Projected final gap: `-0.25 s` (`+1.25 s` net change), uncertainty `±2.29 s`.
  - Outcome: *"Too close to call: estimated gap -0.25s sits inside the ±2.29s uncertainty band."*

### Cross-Race (Race-Held-Out) Validation on 2026 OpenF1 Data
Trained on **`2026 Qatar — Lusail — Race` (`2026-11-29`, `session_key=11428`)** and evaluated on the completely unseen **`2026 United Arab Emirates — Yas Marina — Race` (`2026-12-06`, `session_key=11436`, `973` clean laps)**:

| Model | MAE (s) | RMSE (s) | R² | Test Laps (Unseen Race) |
| --- | ---: | ---: | ---: | ---: |
| Ridge Regression (Baseline) | `0.583` | `1.241` | `0.403` | `973` |
| `HistGradientBoostingRegressor` (fallback) | `0.541` | `1.252` | `0.392` | `973` |

*(On a completely unseen circuit, the tree model achieves lower MAE while Ridge achieves slightly lower RMSE/higher R² because linear reliance on `prev_lap_sec` transfers smoothly across circuits with different baseline lap times.)*

### Optional FastF1 Fallback Results (Verified Earlier)
- **`2022 Abu Dhabi Grand Prix (Race, 2022-11-20)`** loaded unauthenticated via FastF1: Ridge MAE `0.564 s` / R² `0.611`, `HistGradientBoostingRegressor` MAE `0.517 s` / R² `0.682`.
- Seasons **2023–2026** via FastF1 require local F1TV credentials (not required when using OpenF1).

---

## Season Selector Coverage (2020–2026)

- **2023–2026:** Supported directly via the free **OpenF1 Public API** (default demo: **2026**).
- **2020–2022:** Kept selectable in the UI; when OpenF1 is active, the dashboard clearly explains that OpenF1's free historical coverage starts in **2023** (no fabricated sessions). Switch to the optional **FastF1** source in the sidebar to inspect 2020–2022.

---

## Estimated Fuel-Load Assumptions & Limitations

- **Fuel load is NOT measured** by OpenF1 or FastF1. Defaults (`105.0 kg` start, `1.75 kg/lap` burn, `0.030 s/kg` penalty) are adjustable in the sidebar and always labeled **estimated**.
- **Correlation vs Prediction vs Simulation:** Older tyres correlate with slower pace, models predict *observed* lap pace from prior timing and context (not causal tyre wear alone), and undercut/overcut outputs are conditional scenario estimates with uncertainty—never guaranteed position gains.
- **OpenF1 base-join omissions:** `Position`, `TrackStatus`, and `IsAccurate` are not included in the base OpenF1 lap/stint/weather join; pit laps and pace outliers (>112% of session median) are still explicitly flagged.
