"""Streamlit interface for the saved house price prediction model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "house_price_model.pkl"

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: #f5f8fc; }
      .hero {
        padding: 2rem 2.2rem; border-radius: 20px; color: white;
        background: linear-gradient(120deg, #12345a, #2563a6);
        margin-bottom: 1.4rem;
      }
      .hero h1 { color: white; margin: 0; }
      .hero p { color: #e5efff; margin: .5rem 0 0; font-size: 1.05rem; }
      .result-card {
        background: white; border-left: 6px solid #16a36a; border-radius: 12px;
        padding: 1rem 1.3rem; box-shadow: 0 5px 22px rgba(20, 49, 82, .08);
      }
      div[data-testid="stMetric"] {
        background: white; padding: 1rem; border-radius: 12px;
        box-shadow: 0 3px 14px rgba(20, 49, 82, .06);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> dict[str, Any]:
    """Load the trained model once per Streamlit process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python train_model.py` from the project folder first."
        )

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {
        "model",
        "metrics",
        "location_options",
    }.issubset(bundle):
        raise ValueError(
            "The saved model file has an unexpected format. "
            "Run `python train_model.py` to regenerate it."
        )
    return bundle


def format_inr(amount: float) -> str:
    """Format a numeric value with Indian digit grouping."""
    digits = str(max(0, round(amount)))
    if len(digits) <= 3:
        return f"₹{digits}"
    indian_groups = [digits[-3:]]
    preceding = digits[:-3]
    while preceding:
        indian_groups.insert(0, preceding[-2:])
        preceding = preceding[:-2]
    return f"₹{','.join(indian_groups)}"


def reset_inputs() -> None:
    """Restore form defaults when the reset button is submitted."""
    for key, value in {
        "area_sqft": 1200,
        "bedrooms": 3,
        "bathrooms": 2,
        "floors": 1,
        "property_age_years": 5,
        "location": bundle["location_options"][0],
        "parking_available": "Yes",
    }.items():
        st.session_state[key] = value
    st.session_state.prediction = None


st.sidebar.title("🏡 HomeValue")
st.sidebar.caption("A practical house price estimation demo")
page = st.sidebar.radio(
    "Navigate",
    ["Price estimator", "Model performance", "About this project"],
)
st.sidebar.divider()
st.sidebar.info(
    "The included CSV is a synthetic learning dataset. "
    "Predictions are demonstrations, not professional valuations."
)

try:
    bundle = load_model_bundle()
except (FileNotFoundError, OSError, EOFError, ModuleNotFoundError, ValueError) as error:
    st.title("House Price Prediction System")
    st.error(str(error))
    st.stop()

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if page == "Price estimator":
    st.markdown(
        """
        <div class="hero">
          <h1>🏠 House Price Prediction System</h1>
          <p>Explore an estimated property value using a trained Linear Regression model.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "Enter the property details below. The saved model predicts a price in "
        "Indian Rupees without retraining when you open the app."
    )

    with st.form("property_form"):
        st.subheader("Property details")
        first_row = st.columns(3)
        area = first_row[0].number_input(
            "Area (square feet)",
            min_value=100,
            max_value=50000,
            value=1200,
            step=50,
            key="area_sqft",
            help="Enter a property area between 100 and 50,000 sq ft.",
        )
        bedrooms = first_row[1].number_input(
            "Bedrooms",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
            key="bedrooms",
        )
        bathrooms = first_row[2].number_input(
            "Bathrooms",
            min_value=1,
            max_value=20,
            value=2,
            step=1,
            key="bathrooms",
        )

        second_row = st.columns(3)
        floors = second_row[0].number_input(
            "Floors",
            min_value=1,
            max_value=20,
            value=1,
            step=1,
            key="floors",
        )
        age = second_row[1].number_input(
            "Property age (years)",
            min_value=0,
            max_value=200,
            value=5,
            step=1,
            key="property_age_years",
        )
        locations = bundle["location_options"]
        if not locations:
            st.error("No locations are available in the trained model.")
            st.stop()
        location = second_row[2].selectbox(
            "Location", options=locations, key="location"
        )

        third_row = st.columns(3)
        parking = third_row[0].selectbox(
            "Parking availability", options=["Yes", "No"], key="parking_available"
        )
        submitted = third_row[1].form_submit_button(
            "✨ Predict price", type="primary", width="stretch"
        )
        third_row[2].form_submit_button(
            "Reset form", on_click=reset_inputs, width="stretch"
        )

    if submitted:
        property_details = pd.DataFrame(
            [
                {
                    "area_sqft": area,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "floors": floors,
                    "property_age_years": age,
                    "location": location,
                    "parking_available": parking,
                }
            ],
            columns=bundle["feature_columns"],
        )
        try:
            predicted_price = float(bundle["model"].predict(property_details)[0])
        except (TypeError, ValueError, KeyError) as error:
            st.error(f"Could not calculate a prediction: {error}")
        else:
            st.session_state.prediction = predicted_price

    if st.session_state.prediction is not None:
        st.markdown(
            f"""
            <div class="result-card">
              <h3>🎉 Your estimated house price</h3>
              <h1>{format_inr(st.session_state.prediction)}</h1>
              <p>This is a model estimate based on the details provided.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "For learning purposes only. A real valuation depends on current "
            "market conditions, legal status, amenities, and an on-site inspection."
        )

elif page == "Model performance":
    st.title("📊 Model performance")
    st.write(
        "These values are calculated from the held-out test split when you run "
        "`train_model.py`; they are not hand-entered example results."
    )
    metrics = bundle["metrics"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("MAE", format_inr(metrics["mae"]))
    metric_columns[1].metric("MSE", f"{metrics['mse']:,.0f} INR²")
    metric_columns[2].metric("RMSE", format_inr(metrics["rmse"]))
    metric_columns[3].metric("R² score", f"{metrics['r2']:.3f}")
    st.caption(
        "MAE and RMSE are in rupees; lower is better. MSE is in squared rupees. "
        "R² measures variance explained and can be below zero on a poor test split."
    )
    st.write(
        f"Model: **{bundle['model_name']}** · "
        f"Training rows: **{bundle['training_rows']}** · "
        f"Test rows: **{bundle['testing_rows']}**"
    )
    plot_path = PROJECT_DIR / "images" / "actual_vs_predicted.png"
    if plot_path.is_file():
        st.image(
            str(plot_path),
            caption="Test-set actual prices compared with model predictions.",
            width="stretch",
        )
    else:
        st.info("Run `python train_model.py` to generate the evaluation chart.")

elif page == "About this project":
    st.title("ℹ️ About this project")
    st.markdown(
        """
        This beginner-friendly project demonstrates a full tabular ML workflow:

        - Pandas-based CSV validation, duplicate removal, and plausible-value checks.
        - Median/mode imputation and one-hot encoding in a scikit-learn pipeline.
        - A Linear Regression estimator evaluated on a reproducible holdout split.
        - A Joblib model bundle loaded by Streamlit without retraining per request.

        **Data notice:** The bundled sample dataset is synthetic and is intended
        only to make the application runnable. It does not represent current
        real-estate market prices. Replace it with a properly licensed, verified
        local dataset before making decisions from predictions.
        """
    )
