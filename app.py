
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Advertising Targeting Decision Tool",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_models():
    return joblib.load("advertising_models.joblib")

package = load_models()
features = package["feature_cols"]

st.title("Advertising Targeting Decision Tool")
st.write(
    "Compare conversion propensity and uplift-based "
    "advertising targeting strategies."
)

st.info(
    "Educational demonstration using Criteo data. "
    "Predictions estimate campaign assignment effects, "
    "not actual ad exposure effects."
)

# 1. Upload data
st.header("1. Upload Customer Data")

uploaded_file = st.file_uploader(
    "Upload a CSV containing features f0 through f11",
    type=["csv"]
)

if uploaded_file is None:
    st.write("Upload a CSV file to begin the analysis.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

missing = [col for col in features if col not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

if df.empty:
    st.error("The uploaded CSV contains no observations.")
    st.stop()

if len(df) > 50000:
    st.error("Please upload no more than 50,000 rows for this demo.")
    st.stop()

try:
    X = df[features].apply(pd.to_numeric, errors="raise")
except (ValueError, TypeError):
    st.error("All 12 feature columns must contain numeric values.")
    st.stop()

if not np.isfinite(X.to_numpy(dtype=float)).all():
    st.error("Feature columns cannot contain missing or infinite values.")
    st.stop()

st.success(f"Loaded {len(df):,} observations.")
st.dataframe(df.head(10))

# 2. Predict
st.header("2. Model Predictions")

X_scaled = package["scaler"].transform(X)

# Preserve feature names for models trained with DataFrames
def predict_probability(model, scaled):
    if hasattr(model, "feature_names_in_"):
        model_input = pd.DataFrame(
            scaled,
            columns=model.feature_names_in_
        )
    else:
        model_input = scaled

    return model.predict_proba(model_input)[:, 1]

propensity = predict_probability(
    package["baseline_model"], X_scaled
)

p_treatment = predict_probability(
    package["treatment_model"], X_scaled
)

p_control = predict_probability(
    package["control_model"], X_scaled
)

uplift = p_treatment - p_control

results = df.copy()
results["propensity_score"] = propensity
results["predicted_uplift"] = uplift


# Display model prediction results
st.subheader("Prediction Summary")

prediction_summary = pd.DataFrame({
    "Metric": [
        "Mean Conversion Propensity",
        "Mean Treatment Probability",
        "Mean Control Probability",
        "Mean Predicted Uplift"
    ],
    "Value (%)": [
        propensity.mean() * 100,
        p_treatment.mean() * 100,
        p_control.mean() * 100,
        uplift.mean() * 100
    ]
})

st.dataframe(
    prediction_summary.round(4),
    hide_index=True
)

st.subheader("Individual Predictions")

st.dataframe(
    results[
        features + ["propensity_score", "predicted_uplift"]
    ].head(10).round(6)
)


# 3. Targeting decisions
st.header("3. Targeting Strategy")

strategy = st.selectbox(
    "Select targeting strategy",
    ["Uplift Targeting", "Propensity Targeting"]
)

coverage = st.slider(
    "Population to target (%)",
    min_value=10,
    max_value=100,
    value=30,
    step=10
)

score_column = (
    "predicted_uplift"
    if strategy == "Uplift Targeting"
    else "propensity_score"
)

n_target = int(np.ceil(len(results) * coverage / 100))

ranked_indices = results[score_column].nlargest(n_target).index

results["targeted"] = False
results.loc[ranked_indices, "targeted"] = True

selected = results.loc[results["targeted"]]

# 4. Hypothetical business scenario
st.header("4. Cost-Benefit Simulation")

col1, col2 = st.columns(2)

with col1:
    conversion_value = st.number_input(
        "Value per incremental conversion ($)",
        min_value=0.0,
        value=50.0,
        step=5.0
    )

with col2:
    cost_per_user = st.number_input(
        "Cost per targeted user ($)",
        min_value=0.0,
        value=0.05,
        step=0.01,
        format="%.2f"
    )

estimated_incremental = selected["predicted_uplift"].sum()

estimated_revenue = estimated_incremental * conversion_value
targeting_cost = len(selected) * cost_per_user
estimated_net_value = estimated_revenue - targeting_cost

col1, col2, col3 = st.columns(3)

col1.metric("Targeted Users", f"{len(selected):,}")
col2.metric(
    "Predicted Incremental Conversions",
    f"{estimated_incremental:,.2f}"
)
col3.metric(
    "Estimated Net Value",
    f"${estimated_net_value:,.2f}"
)

st.caption(
    "Incremental conversions are calculated by summing T-Learner "
    "predicted uplift scores among selected users. "
    "These are model-based projections, not observed causal effects. "
    "Financial assumptions are hypothetical."
)

# 5. Visualize ranking
st.header("5. Targeting Results")

chart_df = selected[["propensity_score", "predicted_uplift"]].copy()

st.write("Average predictions among selected users:")
st.dataframe(
    pd.DataFrame({
        "Metric": [
            "Mean Conversion Propensity",
            "Mean Predicted Uplift"
        ],
        "Value (%)": [
            chart_df["propensity_score"].mean() * 100,
            chart_df["predicted_uplift"].mean() * 100
        ]
    }).round(4),
    hide_index=True
)

st.write("Top ranked observations:")
st.dataframe(
    selected.sort_values(score_column, ascending=False).head(20)
)

# 6. Download results
st.header("6. Export Results")

csv_data = results.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Targeting Results",
    data=csv_data,
    file_name="targeting_results.csv",
    mime="text/csv"
)

st.caption(
    "This is a demonstration tool, not a validated production "
    "advertising decision system."
)
