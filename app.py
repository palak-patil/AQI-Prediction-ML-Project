import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

# ---------------------------------------------------------
# AQI Prediction using the same model approach as the notebook
# ---------------------------------------------------------

st.set_page_config(
    page_title="AQI Prediction",
    page_icon="🌫️",
    layout="wide"
)

FEATURES = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"
]

@st.cache_resource(show_spinner="Loading dataset and training the models...")
def load_and_train_models():
    data_path = os.path.join(os.path.dirname(__file__), "city_day.csv")
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates().copy()

    feature_cols = [c for c in FEATURES if c in df.columns]
    if not feature_cols:
        raise ValueError("No expected pollutant columns were found in city_day.csv.")
    if "AQI" not in df.columns or "AQI_Bucket" not in df.columns:
        raise ValueError("The dataset must contain AQI and AQI_Bucket columns.")

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["AQI"] = pd.to_numeric(df["AQI"], errors="coerce")

    # Regression model: same split, imputation and Linear Regression as notebook
    reg_data = df.dropna(subset=["AQI"]).copy()
    X_reg = reg_data[feature_cols]
    y_reg = reg_data["AQI"]
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    reg_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LinearRegression())
    ])
    reg_model.fit(X_train_r, y_train_r)
    reg_pred = reg_model.predict(X_test_r)

    reg_metrics = {
        "MAE": mean_absolute_error(y_test_r, reg_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test_r, reg_pred)),
        "R²": r2_score(y_test_r, reg_pred)
    }

    # Classification model: same Decision Tree settings and split as notebook
    cls_data = df.dropna(subset=["AQI_Bucket"]).copy()
    X_cls = cls_data[feature_cols]
    y_cls = cls_data["AQI_Bucket"].astype(str)
    class_counts = y_cls.value_counts()
    stratify_arg = y_cls if class_counts.min() >= 2 else None

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42, stratify=stratify_arg
    )
    tree_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced"
        ))
    ])
    tree_model.fit(X_train_c, y_train_c)
    tree_pred = tree_model.predict(X_test_c)
    tree_accuracy = accuracy_score(y_test_c, tree_pred)

    medians = df[feature_cols].median(numeric_only=True).fillna(0)
    ranges = {}
    for col in feature_cols:
        values = df[col].dropna()
        ranges[col] = {
            "min": float(max(0, values.min())) if len(values) else 0.0,
            "max": float(values.max()) if len(values) else 100.0
        }

    return feature_cols, reg_model, tree_model, medians, ranges, reg_metrics, tree_accuracy, len(df)


st.markdown(
    """
    <style>
    .main {background-color: #f7faff;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(110deg, #0b3b66, #147d9b);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin-bottom: .3rem;}
    .hero p {color: #e8f5ff; margin-bottom: 0;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
      <h1>🌫️ Air Quality Index Prediction</h1>
      <p>Enter pollutant measurements to estimate AQI and its category using Machine Learning.</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption("Machine Learning project • Linear Regression for AQI estimation • Decision Tree for AQI category")

try:
    feature_cols, reg_model, tree_model, medians, ranges, reg_metrics, tree_accuracy, row_count = load_and_train_models()
except Exception as exc:
    st.error(f"Could not load the project dataset or train the models: {exc}")
    st.info("Make sure city_day.csv is uploaded in the same GitHub repository as app.py.")
    st.stop()

st.success(f"Dataset loaded successfully: {row_count:,} rows | {len(feature_cols)} pollutant features")

st.subheader("Enter pollutant measurements")
st.write("Use non-negative values in the same units and scale as the training dataset. The initial values are dataset medians and can be changed.")

with st.form("aqi_prediction_form"):
    st.markdown("**Particulate matter**")
    c1, c2 = st.columns(2)
    input_values = {}
    particulate = [c for c in ["PM2.5", "PM10"] if c in feature_cols]
    for i, col in enumerate(particulate):
        with (c1 if i % 2 == 0 else c2):
            input_values[col] = st.number_input(
                col, min_value=0.0, value=float(medians[col]),
                step=1.0, format="%.2f", help=f"Training-data range: {ranges[col]['min']:.2f} to {ranges[col]['max']:.2f}"
            )

    st.markdown("**Gaseous pollutants and other measurements**")
    others = [c for c in feature_cols if c not in particulate]
    columns = st.columns(3)
    for i, col in enumerate(others):
        with columns[i % 3]:
            input_values[col] = st.number_input(
                col, min_value=0.0, value=float(medians[col]),
                step=0.1 if col in ["CO", "SO2", "O3"] else 1.0,
                format="%.3f",
                help=f"Training-data range: {ranges[col]['min']:.3f} to {ranges[col]['max']:.3f}"
            )

    submitted = st.form_submit_button("🔍 Predict AQI", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([[input_values[c] for c in feature_cols]], columns=feature_cols)
    predicted_aqi = float(reg_model.predict(input_df)[0])
    predicted_category = str(tree_model.predict(input_df)[0])

    st.divider()
    st.subheader("Prediction results")
    result1, result2 = st.columns(2)
    with result1:
        st.metric("Estimated AQI", f"{predicted_aqi:.2f}")
    with result2:
        st.metric("Predicted AQI category", predicted_category)

    if predicted_category.lower() in ["good"]:
        st.success("The Decision Tree model classified these inputs as Good.")
    elif predicted_category.lower() in ["satisfactory", "moderate"]:
        st.info(f"The Decision Tree model classified these inputs as {predicted_category}.")
    else:
        st.warning(f"The Decision Tree model classified these inputs as {predicted_category}.")

    st.caption("This is a model estimate based on the values entered. It is not an official or live AQI reading.")

with st.expander("About the models and evaluation"):
    st.write("The application follows the model approach used in the accompanying academic notebook.")
    st.markdown("**AQI regression — Linear Regression**")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{reg_metrics['MAE']:.2f}")
    m2.metric("RMSE", f"{reg_metrics['RMSE']:.2f}")
    m3.metric("R²", f"{reg_metrics['R²']:.3f}")
    st.markdown("**AQI category — Decision Tree Classifier**")
    st.metric("Test accuracy", f"{tree_accuracy:.3f}")
    st.caption("Metrics are evaluated on a random 80/20 holdout split, as in the notebook. They do not guarantee performance on future dates or unseen cities.")

with st.expander("Project information"):
    st.markdown(
        """
        **Dataset:** `city_day.csv`

        **Input features:** PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene and Xylene.

        **Models:**
        - Linear Regression predicts the numerical AQI value.
        - Decision Tree Classifier predicts the AQI_Bucket category.

        Missing pollutant values are handled using median imputation within each model pipeline.
        """
    )

st.divider()
st.caption("AQI Prediction ML Project • Educational demonstration")
