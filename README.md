# ParkSight

Spatial analytics and patrol allocation for Bengaluru parking enforcement. Built for Flipkart Gridlock 2.0 (Round 2, Theme 1).

[![CI](https://github.com/Rajneesh180/parksight/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajneesh180/parksight/actions/workflows/ci.yml)

## Problem

Citation counts reflect both parking violations and existing enforcement effort. ParkSight explores effort-adjusted hotspot ranking, temporal forecasting and budget-constrained placement of patrol teams. It is a historical decision-support prototype, not a live enforcement system.

## Architecture

```mermaid
flowchart LR
    A[Historical citation CSV] --> B[Cleaning and plate tokenization]
    B --> C[Spatial and daily aggregates]
    C --> D[Priority and effort-adjusted ranking]
    C --> E[Residual GRU forecast]
    D --> F[Greedy weighted maximum coverage]
    E --> F
    C --> G[Aggregate artifacts]
    F --> H[FastAPI and Streamlit]
    G --> H
```

The serving layer reads checked-in Parquet and JSON aggregates, so the dashboard and API can run without raw citation records or neural-network dependencies.

## Historical results

The committed artifacts describe 298,450 parking citations from November 10, 2023 to April 8, 2024, across 7,814 spatial cells. The forecast experiment used 1,500 cells and 19 historical evaluation windows.

| Teams | Forecast-driven coverage | Persistence-driven coverage |
| ---: | ---: | ---: |
| 4 | 22.76% | 21.68% |
| 8 | 32.84% | 32.43% |
| 12 | 40.74% | 38.61% |
| 20 | 49.74% | 47.31% |
| 40 | 63.69% | 61.42% |

Source: [committed deployment backtest](data/deployment_backtest.json). Coverage is a simulated share of recorded citation demand within selected patrol neighborhoods, not measured reductions in congestion or violations. The historical 12-team difference is 2.13 percentage points.

**Evaluation caveat:** these artifacts predate corrections to full-period cell selection, overlapping targets across chronological splits and missing calendar dates. They have not been regenerated under the corrected protocol. The reported improvement is exploratory, not an independently validated generalization claim. Overlapping windows also limit independence of significance tests. Conformal results use retrospective leave-one-window-out calibration; they are not prospective coverage guarantees. The actual-target greedy reference is a heuristic, not an exact oracle.

## Algorithms

- Weighted maximum coverage: BallTree radius neighborhoods, sparse CSR adjacency and incremental uncovered-weight selection. With finite nonnegative weights and a fixed cardinality budget, greedy achieves at least the classical 1 - 1/e approximation to optimal coverage. The radius is expressed in coordinate degrees, not road-network travel distance.
- Forecasting: 21-day input history, seven-day target, persistence plus learned GRU residuals; optional graph ablation. Training-only cell selection and purged chronological target partitions.
- Enforcement adjustment: empirical Bayes shrinkage and negative binomial intensity models using observed device-days as an effort proxy; association is not causal identification.
- Relocation: device continuity across historical periods; heuristic classification, not proof of patrol movement.

## Run locally

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dashboard,service,dev]"
python -m uvicorn parksight.api.main:app
```

API docs: http://127.0.0.1:8000/docs

Dashboard (separate terminal, same environment):

```bash
streamlit run streamlit_app.py
```

Alternatively, use `docker compose up --build`.

## API

| Endpoint | Purpose |
| --- | --- |
| /health | Liveness |
| /hotspots | Ranked spatial cells |
| /plan?teams=12 | Priority-based patrol placement |
| /forecast | Historical forecast artifact |
| /deployment?teams=12 | Forecast-based allocation and top-k baseline |
| /backtest | Historical evaluation curves |
| /transitions, /relocation | Hotspot changes |
| /shifts, /conformal, /impact | Supporting historical reports |

Team budgets and result limits are bounded by API query validation. The API serves historical aggregate data only.

## Tests

```bash
python -m pip install -e ".[service,dev]"
python -m pytest -q
```

CI exercises Python 3.11 and 3.12. Tests compare greedy coverage with exhaustive optima on small instances, check target-date separation and calendar gaps, and exercise the API against committed aggregate artifacts.

## Data and reproducibility

Raw citation CSVs and original experiment driver scripts are not included. Serving and regression tests are reproducible with this repository; full model retraining and historical metric reproduction are not currently independently reproducible. Raw-data ingestion requires a nonempty private PARKSIGHT_SALT and an authorized source dataset. Never commit raw vehicle identifiers or secret values. Plate tokenization is pseudonymization, not a guarantee of anonymity.

Source modules: `ingest/`, `impact/`, `forecast/`, `optimize/`, `analysis/`, `scoring/`, `api/`, `dashboard/` under `src/parksight/`.
