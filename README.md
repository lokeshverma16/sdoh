# CDC PLACES Health Risk Analysis

## Overview
This project analyzes CDC PLACES county-level health data to predict and explain diabetes prevalence across U.S. counties using behavioral, chronic, and social risk factors. It provides:
- An end‑to‑end data science workflow (EDA → preprocessing → modeling → interpretation)
- A Streamlit dashboard for exploration and decision support
- Geographic visualizations to highlight spatial disparities

## Objectives
- Predict county-level diabetes prevalence (crude prevalence %) using CDC PLACES indicators
- Identify the most predictive risk factors and regional disparities
- Provide actionable insights and reproducible artifacts for public health planning

## Data Source
- CDC PLACES: Local Data for Better Health, 2024 Release (County)
- Citation: Centers for Disease Control and Prevention. PLACES: Local Data for Better Health. Available at `https://www.cdc.gov/places`.
- Note: Place the raw CSV (e.g., `County Data GIS Friendly Format 2024.csv`) in `data/raw/`.

## Model Performance (Summary)
After running the notebook (`notebooks/health_risk_analysis.ipynb`), the following metrics are computed for the test set:
- Best Model: Random Forest or XGBoost (depending on availability)
- R² (test): [fill after run]
- RMSE (test): [fill after run]
- MAE (test): [fill after run]

You can also view performance in the Streamlit dashboard sidebar.

## Key Findings (Examples)
- Obesity, hypertension, physical inactivity, and smoking are typically the strongest correlates of diabetes prevalence.
- Clear regional disparities often emerge in the South and Appalachian regions.
- County-level outliers (high predicted, low actual) may indicate protective access or policies; the converse may flag unmet need.
- A composite PCA risk score can summarize multiple risk factors for monitoring and targeting.

## How to Run
1. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Add CDC PLACES county CSV to `data/raw/` (e.g., `County Data GIS Friendly Format 2024.csv`).
3. Open and run the notebook:
   - `notebooks/health_risk_analysis.ipynb` (runs EDA, preprocessing, modeling, interpretation)
   - The notebook saves processed datasets and maps to `data/processed/` and `outputs/`.
4. Launch the dashboard:
   ```bash
   streamlit run app/dashboard.py
   ```

## File Structure
- `data/`
  - `raw/`: Raw CDC PLACES input files
  - `processed/`: Train/test splits, metadata, and saved model artifacts
- `notebooks/`
  - `health_risk_analysis.ipynb`: Main analysis
- `src/`
  - Project utilities (initialized as a package)
- `app/`
  - `app.py`: Placeholder app
  - `dashboard.py`: Interactive dashboard (Plotly/Streamlit)
- `outputs/`
  - Exported visuals and reports (maps, charts, final report, data dictionary)
- `requirements.txt`, `.gitignore`, `README.md`

## Notes
- The dashboard loads the best saved model from `data/processed/` (created by the notebook) and the raw dataset from `data/raw/`.
- Mapping outputs (Plotly and Folium) are saved under `outputs/` when the relevant notebook cells are executed.
