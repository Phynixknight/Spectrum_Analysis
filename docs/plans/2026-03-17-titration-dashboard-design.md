# Titration Dashboard Design (2026-03-17)

## Goal
Build a Flask-backed dashboard that accepts a titration CSV, runs analysis via `analyze_titration.py`, and visualizes trends. Primary emphasis: reactant/product/impurity trends. Secondary: key-band heatmap and PCA trajectory with change points.

## Architecture
- Frontend: single-page app (static HTML/CSS/JS) using D3 for all plots.
- Backend: Flask service with two routes:
  - `GET /` serves the dashboard.
  - `POST /analyze` accepts CSV + parameters, runs analysis script, returns JSON payload.

## Data Flow
1. User uploads CSV + chooses baseline method (percentile/ALS).
2. Flask saves file to temp directory.
3. Flask executes `analyze_titration.py` with parameters.
4. Flask reads `analysis_summary.json` and `material_trends.csv`.
5. Flask returns a JSON response to the frontend.
6. Frontend renders charts and summary.

## Visual Layout
- Top: large multi-line chart (reactant/product/impurity trends) with hover and legend toggle.
- Middle: heatmap of baseline-removed spectra (time x wavelength) with key bands highlighted.
- Bottom-left: PC1/PC2 trajectory, time-coded points and change-point markers.
- Bottom-right: fluorescence baseline trend mini-chart + key stats.
- Right side: upload area and parameter controls.

## Error Handling
- 400 for missing/invalid CSV.
- 500 for analysis failure, error message returned for display.
- Missing molar ratio columns gracefully degrades (trend area shows empty state).

## Testing
- Manual test with `datasets/raw/滴定实验1027.csv`.
- Minimal synthetic CSV to validate missing columns and error messaging.
