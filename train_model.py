"""Clean the housing CSV, train a Linear Regression model, and save its artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "housing.csv"
MODEL_PATH = PROJECT_DIR / "models" / "house_price_model.pkl"
PLOT_PATH = PROJECT_DIR / "images" / "actual_vs_predicted.png"

FEATURE_COLUMNS = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "floors",
    "property_age_years",
    "location",
    "parking_available",
]
NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "floors",
    "property_age_years",
]
CATEGORICAL_FEATURES = ["location", "parking_available"]
TARGET_COLUMN = "price_inr"


def load_and_clean_data(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the CSV, remove duplicates and invalid records, and normalize values."""
    if not path.is_file():
        raise FileNotFoundError(f"Housing dataset not found: {path}")

    data = pd.read_csv(path)
    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    data = data[FEATURE_COLUMNS + [TARGET_COLUMN]].drop_duplicates().copy()

    for column in NUMERIC_FEATURES + [TARGET_COLUMN]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    location = data["location"].astype("string").str.strip().str.title()
    data["location"] = location.astype(object).where(location.notna(), np.nan)

    parking = data["parking_available"].astype("string").str.strip().str.casefold()
    normalized_parking = parking.map(
        {
            "yes": "Yes",
            "true": "Yes",
            "1": "Yes",
            "no": "No",
            "false": "No",
            "0": "No",
        }
    )
    data["parking_available"] = normalized_parking.astype(object).where(
        normalized_parking.notna(), np.nan
    )

    # Keep plausible property records; missing feature values are imputed in the pipeline.
    valid = data[TARGET_COLUMN].notna() & (data[TARGET_COLUMN] > 0)
    valid &= data["area_sqft"].isna() | data["area_sqft"].between(100, 50000)
    valid &= data["bedrooms"].isna() | data["bedrooms"].between(1, 20)
    valid &= data["bathrooms"].isna() | data["bathrooms"].between(1, 20)
    valid &= data["floors"].isna() | data["floors"].between(1, 20)
    valid &= data["property_age_years"].isna() | data[
        "property_age_years"
    ].between(0, 200)
    data = data.loc[valid].reset_index(drop=True)

    if len(data) < 5:
        raise ValueError(
            "At least five valid rows are required to train and evaluate the model."
        )
    if data["location"].notna().sum() == 0:
        raise ValueError("The dataset must contain at least one valid location.")
    if data["parking_available"].notna().sum() == 0:
        raise ValueError("The dataset must contain at least one valid parking value.")

    return data


def build_model() -> Pipeline:
    """Create a preprocessing and Linear Regression pipeline."""
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessing),
            ("regressor", LinearRegression()),
        ]
    )


def train_and_save_model() -> dict[str, Any]:
    """Train, evaluate on held-out rows, and persist the app-ready model bundle."""
    data = load_and_clean_data()
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mean_squared_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }

    bundle: dict[str, Any] = {
        "model": model,
        "metrics": metrics,
        "feature_columns": FEATURE_COLUMNS,
        "location_options": sorted(data["location"].dropna().unique().tolist()),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "cleaned_rows": int(len(data)),
        "model_name": "Linear Regression",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=predictions, color="#2563eb", s=65, ax=axis)
    low = min(float(y_test.min()), float(np.min(predictions)))
    high = max(float(y_test.max()), float(np.max(predictions)))
    axis.plot([low, high], [low, high], linestyle="--", color="#ef4444")
    axis.set(
        title="Actual vs Predicted House Prices (Test Set)",
        xlabel="Actual price (INR)",
        ylabel="Predicted price (INR)",
    )
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=160)
    plt.close(figure)

    print(f"Cleaned dataset rows: {len(data)}")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Test-set MAE (INR):  {metrics['mae']:,.2f}")
    print(f"Test-set MSE:  {metrics['mse']:,.2f}")
    print(f"Test-set RMSE (INR): {metrics['rmse']:,.2f}")
    print(f"Test-set R-squared: {metrics['r2']:.4f}")
    print(f"Actual-vs-predicted chart saved to: {PLOT_PATH}")
    return bundle


if __name__ == "__main__":
    train_and_save_model()
