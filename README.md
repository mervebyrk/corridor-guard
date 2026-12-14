# CorridorGuard

**Software-first cellular dead-zone visibility, calibrated Conformal ETA, 160-byte GSM-7 SMS telemetry, and anomaly-triggered AI Check-Call automation for road freight logistics.**

> See [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) for the full problem statement, market research, architecture rationale, and Turkish technical specification.

---

## Why CorridorGuard?

In road freight corridors—mountain passes (Bolu, Zigana, Taurus), tunnels, rural highways, and border crossings—4G mobile internet drops frequently. Legacy telematics store GPS logs locally until signal returns, leaving dispatchers blind during dead zones and forcing disruptive manual **Check-Calls** to drivers.

CorridorGuard solves this **without replacing existing fleet hardware**:

1. **Corridor & Dead-Zone Intelligence (`corridor_guard.corridor`, `corridor_guard.ml`)**
   - Combines real public cellular coverage data (**Ookla Speedtest Open Data** + **OpenCelliD**), **OpenStreetMap** highway/tunnel geometry, and **Open-Meteo** weather.
   - Pre-caches the upcoming 200–300 km of dead zones, truck restrictions, and weather forecasts on the driver client (**Predictive Edge Caching**).
   - Uses **voyage-level zero-leakage CatBoost + Mondrian Split Conformal Prediction** to compute calibrated dead-zone exit windows (e.g., *"In 22 km dead zone; exit window 14:18–14:27 UTC, 95% confidence"*).
2. **Low-Bandwidth Hybrid Comms (`corridor_guard.comms`)**
   - Buffers routine telemetry in local SQLite (`LocalTelemetryBuffer`) when 4G drops.
   - Packs critical anomalies into a single **<=160-septet GSM-7 basic SMS** (`CG1` protocol) with automatic Turkish diacritic transliteration and **CRC-8/SMBUS** integrity verification—compatible directly with standard SMS gateways (Netgsm, İleti Merkezi, Twilio) without binary PDU requirements.
3. **Anomaly-Triggered AI Check-Call Agent (`corridor_guard.agent`)**
   - Suppresses false-alarm check-calls during expected dead-zone transits.
   - Triggers only on overdue dead-zone exits, unexpected stops, or route deviations.
   - Parses one-sentence Turkish/English driver replies into Pydantic-validated structured events (`trafik | ariza | hava | mola | yukleme | diger`), updated Conformal ETA windows, and customer notifications—supporting **zero-key Demo Mode**, **BYOK (OpenAI, Claude, Grok)**, and **local Ollama**.

---

## Repository Structure

```text
corridor-guard/
├── .github/workflows/ci.yml             # Ruff lint/format + pytest (incl. leakage & conformal checks)
├── notebooks/
│   ├── 01_corridor_etl_colab.ipynb      # DuckDB ETL: Ookla S3 + OpenCelliD + OSM + Open-Meteo -> Parquet
│   └── 02_train_conformal_eta.ipynb     # TUM Truck Dataset -> zero-leakage CatBoost + Conformal ETA
├── data/processed/                      # Compact Parquet outputs from Colab (~2–15 MB)
├── artifacts/                           # Trained eta_model.cbm, conformal_calib.json, eval_metrics.json
├── src/corridor_guard/
│   ├── adapters/                        # TelemetryAdapter ABC + Arvento/Mobiliz/Traccar/Standard CSV
│   ├── corridor/                        # DeadZoneMap, OpenMeteoClient, CorridorEdgeCache
│   ├── ml/                              # voyage_level_split, ConformalETAPredictor, AnomalyDetector
│   ├── comms/                           # 160-septet GSM-7 SMS codec + SQLite LocalTelemetryBuffer
│   ├── agent/                           # CheckCallAgent + Demo / OpenAI / Claude / Grok / Ollama
│   └── replay/                          # Real-Data Replay + Controlled Fault Injection engine
├── app/streamlit_app.py                 # Operations Control Tower + Driver View (TR / EN)
├── tests/                               # Deterministic pytest suite
└── PROJECT_BLUEPRINT.md                 # Full architectural & research specification (TR)
```

---

## Quickstart

### 1. Local Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,app]"
```

Run tests and linter:

```bash
pytest -v
ruff check src tests app
```

Launch the interactive Streamlit demo (works with zero API keys):

```bash
streamlit run app/streamlit_app.py
```

### 2. Real-Data Colab → GitHub Workflow

Heavy public datasets (**TUM Heavy-Duty Truck Dataset** ~9.7 GB, **Ookla Open Data** AWS S3 Parquet, **OpenCelliD**, **OSM Turkey**) are processed in Google Colab using **DuckDB / Polars** to avoid local RAM/disk bottlenecks:

1. Open [notebooks/01_corridor_etl_colab.ipynb](notebooks/01_corridor_etl_colab.ipynb) in Google Colab to generate:
   - `data/processed/ist_bolu_ank_corridor.parquet`
   - `data/processed/deadzones_tr.parquet`
   - `data/processed/sample_replay_trip.parquet`
2. Open [notebooks/02_train_conformal_eta.ipynb](notebooks/02_train_conformal_eta.ipynb) in Google Colab to train and calibrate on the TUM dataset and export:
   - `artifacts/eta_model.cbm`
   - `artifacts/conformal_calib.json`
   - `artifacts/eval_metrics.json`
3. Commit those lightweight artifacts into `data/processed/` and `artifacts/`—the Streamlit Control Tower will automatically load them on launch.

---

## Verified Real-Data Benchmarks

### 1. O-4 Istanbul – Bolu – Ankara Corridor (`data/processed/`)
- **Road Geometry:** 644 OSM motorway/tunnel ways (11,344 nodes → 354 waypoints, **409.5 km**).
- **Cellular Coverage:** 7,139 real Ookla mobile tiles in bounding box (**1,491** intersecting O-4), combined with Open-Meteo terrain elevation/grade and archive weather → **13 real dead-zone polygons** (up to 20.6 km contiguous zero/weak-signal stretches and Bolu Mountain Tunnel).
- **Normal Transit Check-Call Suppression:** **100%** false-alarm suppression across 96 dead-zone replay steps (0 unnecessary driver calls).

### 2. Zero-Leakage Conformal ETA on TUM DT-CARGO (`artifacts/`)
Trained on **25,337 real Class-N3 heavy truck highway legs** across **6,704 distinct tours** (from 151,598 raw tracks in Zenodo `10.5281/zenodo.16411298`), split strictly by `(vehicle_id, tour_id)` and chronologically (**4,022 train / 1,341 calib / 1,341 future test tours**, causal `shift(1)` speed features only):

| Held-Out Future Test Subset | Samples | MAE (min) | RMSE (min) | Target Coverage | Empirical Coverage | Mean Width (min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 9,736 | 11.05 | 16.06 | 95.0% | **94.03%** | 62.41 |
| **Dead-Zone / Signal-Loss Exposed** | 8,761 | 11.46 | 16.60 | 95.0% | **94.01%** | 64.83 |
| **Open Road** | 975 | 7.39 | 9.98 | 95.0% | **94.26%** | 40.64 |

---

## Engineering Guarantees

- **Zero Data Leakage:** `corridor_guard.ml.split.voyage_level_split` splits strictly by `trip_id` and trip start timestamp, enforced by `assert_no_trip_leakage` and automated tests in `tests/test_leakage.py`.
- **Finite-Sample Conformal Validity:** `ConformalETAPredictor` uses the exact order-statistic split conformal quantile $\lceil(n+1)(1-\alpha)\rceil / n$ with Mondrian regime stratification (`dead_zone` vs. `open_road`).
- **Strict Single-SMS Guarantee:** `encode_sms` guarantees `<= 160` single-septet GSM-7 basic characters with CRC-8/SMBUS verification.

---

## License & Data Attribution

- **Source Code:** Licensed under the [MIT License](LICENSE).
- **Open Data Attribution:**
  - **Ookla Speedtest Open Data** is licensed under **CC BY-NC-SA 4.0** and is used strictly for open-source R&D and benchmarking. Commercial deployments replace Ookla tiles with customer fleet telematics coverage logs via `TelemetryAdapter`.
  - **OpenStreetMap** data © OpenStreetMap contributors (ODbL).
  - **OpenCelliD** data licensed under CC BY-SA 4.0.
  - **Open-Meteo** weather data licensed under CC BY 4.0.
  - **TUM Heavy-Duty Truck Dataset** (Zenodo, 2025) used for heavy-vehicle ETA calibration.
