import os
import json
import glob
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="🏥 CDC PLACES Health Risk Explorer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Configuration and paths
# -----------------------------
RAW_FILE = os.path.join("data", "raw", "County Data GIS Friendly Format 2024.csv")
PROCESSED_DIR = os.path.join("data", "processed")

EXPECTED_FEATURES = [
    "CSMOKING_CrudePrev", "BINGE_CrudePrev", "LPA_CrudePrev", "SLEEP_CrudePrev",
    "OBESITY_CrudePrev", "BPHIGH_CrudePrev", "DEPRESSION_CrudePrev",
    "DISABILITY_CrudePrev", "ISOLATION_CrudePrev",
]
TARGET_COL = "DIABETES_CrudePrev"
ID_COLS = ["StateAbbr", "StateDesc", "CountyName", "CountyFIPS", "TotalPopulation"]

# -----------------------------
# Load data and model
# -----------------------------
@st.cache_data(show_spinner=True)
def load_raw_data() -> pd.DataFrame:
    if not os.path.exists(RAW_FILE):
        st.error(f"Raw dataset not found at {RAW_FILE}. Please place the file.")
        return pd.DataFrame()
    df = pd.read_csv(RAW_FILE)
    return df

@st.cache_resource(show_spinner=True)
def load_best_model_and_metadata():
    # Find model
    model_paths = sorted(glob.glob(os.path.join(PROCESSED_DIR, "best_model_*.joblib")))
    model = None
    model_name = None
    if model_paths:
        model_path = model_paths[-1]
        try:
            model = joblib.load(model_path)
            model_name = os.path.basename(model_path).replace("best_model_", "").replace(".joblib", "")
        except Exception as e:
            st.warning(f"Failed to load saved model: {e}")
    else:
        st.info("No saved model found in data/processed. The dashboard will still render using exploratory analyses.")

    # Load metadata.json if present
    metadata_path = os.path.join(PROCESSED_DIR, "metadata.json")
    metadata = {}
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        except Exception as e:
            st.warning(f"Failed to load metadata.json: {e}")

    return model, model_name, metadata

raw_df = load_raw_data()
model, model_name, metadata = load_best_model_and_metadata()

# Derive features present
present_features = metadata.get("present_features") if metadata else None
if not present_features:
    present_features = [c for c in EXPECTED_FEATURES if c in raw_df.columns]

skewed_cols = metadata.get("skewed_cols") if metadata else None
if not skewed_cols:
    # compute from data later after coercion
    skewed_cols = []

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.title("Filters")
if not raw_df.empty and "StateAbbr" in raw_df.columns:
    states = sorted(raw_df["StateAbbr"].dropna().unique().tolist())
else:
    states = []

selected_states = st.sidebar.multiselect("Select states", options=states, default=states)

pop_min = int(raw_df.get("TotalPopulation", pd.Series([0])).min() or 0)
pop_max = int(raw_df.get("TotalPopulation", pd.Series([0])).max() or 0)
pop_range = st.sidebar.slider(
    "Population range", min_value=pop_min, max_value=pop_max, value=(pop_min, pop_max), step=1
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model Performance")
sidebar_metrics_placeholder = st.sidebar.empty()

# -----------------------------
# Preprocessing for inference
# -----------------------------
@st.cache_data(show_spinner=False)
def preprocess_for_model(df: pd.DataFrame):
    if df.empty:
        return df, None, None

    work = df.copy()

    # Keep identifiers
    id_cols_present = [c for c in ID_COLS if c in work.columns]

    # Coerce numeric for features + target
    for col in set(present_features + [TARGET_COL]):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    # Clip crude prevalence to [0, 100]
    for col in present_features + ([TARGET_COL] if TARGET_COL in work.columns else []):
        if col in work.columns:
            work[col] = work[col].clip(lower=0, upper=100)

    # Impute medians
    imputer = SimpleImputer(strategy="median")
    X_raw = work[present_features]
    X_imputed = pd.DataFrame(imputer.fit_transform(X_raw), columns=present_features, index=work.index)

    # Skewness / log1p
    cols_for_log = skewed_cols
    if not cols_for_log:
        sk = X_imputed.skew(numeric_only=True)
        cols_for_log = sk[sk.abs() > 0.75].index.tolist()

    X_log = X_imputed.copy()
    for c in cols_for_log:
        if c in X_log.columns:
            X_log[c] = np.log1p(X_log[c])

    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_log), columns=X_log.columns, index=X_log.index)

    # Assemble output
    processed = pd.concat([work[id_cols_present], X_scaled], axis=1)
    if TARGET_COL in work.columns:
        processed[TARGET_COL] = work[TARGET_COL].values

    return processed, imputer, scaler

processed_df, imputer, scaler = preprocess_for_model(raw_df)

# Apply sidebar filters
filtered = processed_df.copy()
if selected_states:
    if "StateAbbr" in filtered.columns:
        filtered = filtered[filtered["StateAbbr"].isin(selected_states)]
if "TotalPopulation" in filtered.columns:
    filtered = filtered[(filtered["TotalPopulation"] >= pop_range[0]) & (filtered["TotalPopulation"] <= pop_range[1])]

# -----------------------------
# Evaluate model (optional metrics)
# -----------------------------
def evaluate_model_for_sidebar(df: pd.DataFrame):
    if df.empty or model is None or TARGET_COL not in df.columns:
        return None
    try:
        X = df[present_features]
        y = df[TARGET_COL].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)
        y_pred_tr = model.predict(X_train)
        y_pred_te = model.predict(X_test)
        return {
            "train": {
                "R2": r2_score(y_train, y_pred_tr),
                "RMSE": mean_squared_error(y_train, y_pred_tr, squared=False),
                "MAE": mean_absolute_error(y_train, y_pred_tr),
            },
            "test": {
                "R2": r2_score(y_test, y_pred_te),
                "RMSE": mean_squared_error(y_test, y_pred_te, squared=False),
                "MAE": mean_absolute_error(y_test, y_pred_te),
            },
        }
    except Exception as e:
        st.warning(f"Could not evaluate model: {e}")
        return None

metrics = evaluate_model_for_sidebar(processed_df)
with sidebar_metrics_placeholder.container():
    if metrics:
        c1, c2, c3 = st.columns(3)
        c1.metric("Test R²", f"{metrics['test']['R2']:.3f}")
        c2.metric("Test RMSE", f"{metrics['test']['RMSE']:.2f}")
        c3.metric("Test MAE", f"{metrics['test']['MAE']:.2f}")
        st.caption(f"Model: {model_name or 'N/A'}")
    else:
        st.write("Model metrics unavailable.")

# -----------------------------
# Title and header
# -----------------------------
st.title("🏥 CDC PLACES Health Risk Explorer")
st.caption("Interactive dashboard for exploring county-level diabetes risk and related factors.")

# -----------------------------
# KPIs: overview metrics
# -----------------------------
with st.container():
    c1, c2, c3 = st.columns(3)
    total_counties = len(raw_df) if not raw_df.empty else 0
    num_states = raw_df["StateAbbr"].nunique() if "StateAbbr" in raw_df.columns else 0
    total_pop = int(raw_df.get("TotalPopulation", pd.Series([0])).sum()) if not raw_df.empty else 0
    c1.metric("Total Counties", f"{total_counties:,}")
    c2.metric("States", f"{num_states:,}")
    c3.metric("Total Population", f"{total_pop:,}")

st.markdown("---")

# -----------------------------
# Interactive scatter: diabetes vs selected feature
# -----------------------------
with st.container():
    st.subheader("Diabetes vs Selected Feature")
    feature_choice = st.selectbox("Select feature", options=present_features, index=present_features.index("OBESITY_CrudePrev") if "OBESITY_CrudePrev" in present_features else 0)
    scatter_df = filtered.dropna(subset=[feature_choice])
    y_col = TARGET_COL if TARGET_COL in scatter_df.columns else None
    if y_col:
        fig = px.scatter(
            scatter_df,
            x=feature_choice,
            y=y_col,
            color="StateAbbr" if "StateAbbr" in scatter_df.columns else None,
            hover_data=[c for c in ["CountyName", "StateAbbr", "TotalPopulation"] if c in scatter_df.columns],
            trendline="ols",
            template="plotly_white",
        )
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Target column not available in filtered data.")

st.markdown("---")

# -----------------------------
# Predictions across filtered data
# -----------------------------
@st.cache_data(show_spinner=False)
def predict_all(df_processed: pd.DataFrame):
    df = df_processed.copy()
    if model is None:
        df["y_pred"] = np.nan
        return df
    try:
        preds = model.predict(df[present_features])
        df["y_pred"] = preds
    except Exception as e:
        st.warning(f"Prediction failed: {e}")
        df["y_pred"] = np.nan
    return df

pred_df = predict_all(filtered)

# -----------------------------
# Top 20 highest risk counties table
# -----------------------------
with st.container():
    st.subheader("Top 20 Highest Predicted Risk Counties")
    if "y_pred" in pred_df.columns and not pred_df["y_pred"].isna().all():
        cols = [c for c in ["CountyName", "StateAbbr", "StateDesc", "TotalPopulation", "y_pred", TARGET_COL] if c in pred_df.columns]
        top20 = pred_df.sort_values("y_pred", ascending=False).head(20)[cols]
        st.dataframe(top20, use_container_width=True)
        st.download_button(
            label="Download Top 20 as CSV",
            data=top20.to_csv(index=False),
            file_name="top20_highest_predicted_risk_counties.csv",
            mime="text/csv",
        )
    else:
        st.info("Predictions not available. Ensure a saved model exists in data/processed.")

st.markdown("---")

# -----------------------------
# State comparison bar chart (avg predicted vs actual)
# -----------------------------
with st.container():
    st.subheader("State Comparison: Average Diabetes (Predicted vs Actual)")
    if {"StateAbbr", "y_pred"}.issubset(pred_df.columns) and TARGET_COL in pred_df.columns:
        state_cmp = pred_df.groupby("StateAbbr").agg(
            avg_pred=("y_pred", "mean"),
            avg_actual=(TARGET_COL, "mean"),
            n=("y_pred", "size")
        ).reset_index()
        state_cmp = state_cmp.sort_values("avg_pred", ascending=False)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=state_cmp["StateAbbr"], y=state_cmp["avg_pred"], name="Predicted"))
        fig.add_trace(go.Bar(x=state_cmp["StateAbbr"], y=state_cmp["avg_actual"], name="Actual"))
        fig.update_layout(barmode="group", template="plotly_white", height=450, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data for state comparison.")

st.markdown("---")

# -----------------------------
# Feature importance chart
# -----------------------------
with st.container():
    st.subheader("Feature Importance")
    if model is not None:
        try:
            # Try tree-based importances
            model_step = getattr(model, "named_steps", {}).get("model", model)
            if hasattr(model_step, "feature_importances_"):
                importances = pd.Series(model_step.feature_importances_, index=present_features).sort_values(ascending=True)
                fig = px.bar(
                    importances.tail(20),
                    x=importances.tail(20).values,
                    y=importances.tail(20).index,
                    orientation="h",
                    labels={"x": "Importance", "y": "Feature"},
                    template="plotly_white",
                )
                fig.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)
            elif hasattr(model_step, "coef_"):
                coefs = pd.Series(np.ravel(model_step.coef_), index=present_features).sort_values()
                fig = px.bar(
                    coefs,
                    x=coefs.values,
                    y=coefs.index,
                    orientation="h",
                    labels={"x": "Coefficient", "y": "Feature"},
                    template="plotly_white",
                )
                fig.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Model does not expose feature importances or coefficients.")
        except Exception as e:
            st.warning(f"Could not compute feature importances: {e}")
    else:
        st.info("No model loaded.")

st.markdown("---")

# -----------------------------
# Predictions for user-selected counties
# -----------------------------
with st.container():
    st.subheader("Predict for Selected Counties")
    if not pred_df.empty and "CountyName" in pred_df.columns:
        county_options = (
            pred_df[["CountyName", "StateAbbr"]]
            .astype(str)
            .agg(
                lambda r: f"{r['CountyName']}, {r['StateAbbr']}" if r['StateAbbr'] and r['CountyName'] else None,
                axis=1,
            )
            .dropna()
            .unique()
            .tolist()
        )
        selection = st.multiselect("Choose counties", options=sorted(county_options))
        if selection:
            # Parse back to filter
            sels = [s.split(", ") for s in selection]
            sel_df = pred_df.copy()
            sel_df["label"] = sel_df.get("CountyName", "").astype(str) + ", " + sel_df.get("StateAbbr", "").astype(str)
            out = sel_df[sel_df["label"].isin(selection)]
            show_cols = [c for c in ["CountyName", "StateAbbr", TARGET_COL, "y_pred", "TotalPopulation"] if c in out.columns]
            st.dataframe(out[show_cols], use_container_width=True)
            st.download_button(
                label="Download Selected Predictions",
                data=out[show_cols].to_csv(index=False),
                file_name="selected_counties_predictions.csv",
                mime="text/csv",
            )
        else:
            st.caption("Select one or more counties to view predictions.")
    else:
        st.info("County details unavailable for predictions.")

# -----------------------------
# Download full results
# -----------------------------
with st.container():
    st.subheader("Download Results")
    if not pred_df.empty:
        st.download_button(
            label="Download Filtered Results (CSV)",
            data=pred_df.to_csv(index=False),
            file_name="filtered_results.csv",
            mime="text/csv",
        )
    else:
        st.caption("No results to download.")

