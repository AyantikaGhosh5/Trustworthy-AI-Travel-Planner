
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "recommendation_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "recommendation_model_metadata.json"
DATA_PATH = BASE_DIR / "data" / "processed" / "destination_features.csv"


# ============================================================
# MODEL FEATURES
# ============================================================

FEATURE_COLUMNS = [
    "state",
    "district",
    "best_month",
    "average_budget_inr",
    "popularity_score",
    "category",
    "rating",
    "entry_fee_inr",
    "duration_hours",
    "crowd_level",
    "price_per_night_inr",
    "rating_hotel",
    "mode",
    "distance_km",
    "travel_time_hours",
    "cost_inr",
    "traffic",
    "reliability_score",
    "month",
    "temperature_c",
    "rain_probability_pct",
    "condition",
    "weather_score",
    "rain_risk_score",
    "hotel_price_log",
    "transport_cost_log",
    "entry_fee_log"
]


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# ============================================================
# 2. LOAD DESTINATION DATA
# ============================================================

def load_destination_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Destination dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURE_COLUMNS + ["destination_id"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required dataset columns: {missing_columns}"
        )

    return df


# ============================================================
# 3. VALIDATE INPUT DATA
# ============================================================

def validate_input(input_data):

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    elif isinstance(input_data, list):
        input_data = pd.DataFrame(input_data)

    elif isinstance(input_data, pd.DataFrame):
        input_data = input_data.copy()

    else:
        raise TypeError(
            "Input must be a dictionary, list of dictionaries, "
            "or pandas DataFrame."
        )

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    missing_features = [
        column for column in FEATURE_COLUMNS
        if column not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required model features: {missing_features}"
        )

    # Keep only the exact features used during training.
    model_input = input_data[FEATURE_COLUMNS].copy()

    return model_input


# ============================================================
# 4. GENERATE SUITABILITY PREDICTIONS
# ============================================================

def predict_suitability(input_data):

    model = load_model()

    model_input = validate_input(input_data)

    predictions = model.predict(model_input)

    predictions = np.asarray(predictions, dtype=float)

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Model generated invalid prediction values."
        )

    predictions = np.clip(predictions, 0, 100)

    result = model_input.copy()

    result["predicted_suitability_score"] = predictions

    return result


# ============================================================
# 5. GET TOP DESTINATION RECOMMENDATIONS
# ============================================================

def get_recommendations(
    state=None,
    category=None,
    budget=None,
    best_month=None,
    top_n=10
):

    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    if budget is not None:
        try:
            budget = float(budget)
        except (TypeError, ValueError):
            raise ValueError("Budget must be a valid number.")

        if not np.isfinite(budget) or budget < 0:
            raise ValueError("Budget must be a non-negative finite number.")

    df = load_destination_data()

    # Filter by state.
    if state is not None:
        if not isinstance(state, str):
            raise ValueError("State must be a string.")

        df = df[
            df["state"].astype(str).str.strip().str.casefold()
            == state.strip().casefold()
        ]

    # Filter by destination category.
    if category is not None:
        if not isinstance(category, str):
            raise ValueError("Category must be a string.")

        df = df[
            df["category"].astype(str).str.strip().str.casefold()
            == category.strip().casefold()
        ]

    # Filter by budget.
    if budget is not None:
        budget_values = pd.to_numeric(
            df["average_budget_inr"],
            errors="coerce"
        )

        df = df[
            budget_values.notna()
            & (budget_values <= budget)
        ]

    # Filter by best travel month.
    if best_month is not None:
        if not isinstance(best_month, str):
            raise ValueError("Best month must be a string.")

        df = df[
            df["best_month"].astype(str).str.strip().str.casefold()
            == best_month.strip().casefold()
        ]

    result_columns = [
        "destination_id",
        "state",
        "district",
        "category",
        "rating",
        "average_budget_inr",
        "duration_hours",
        "predicted_suitability_score"
    ]

    if df.empty:
        return pd.DataFrame(columns=result_columns)

    # Generate predictions.
    predictions = predict_suitability(df)

    df = df.copy()

    df["predicted_suitability_score"] = (
        predictions["predicted_suitability_score"].values
    )

    # Remove records without destination IDs.
    df = df.dropna(subset=["destination_id"])

    # Sort by suitability score.
    df = df.sort_values(
        by="predicted_suitability_score",
        ascending=False
    )

    # Keep only the highest-scoring row per destination.
    df = df.drop_duplicates(
        subset=["destination_id"],
        keep="first"
    )

    available_columns = [
        column for column in result_columns
        if column in df.columns
    ]

    return (
        df[available_columns]
        .head(top_n)
        .reset_index(drop=True)
    )


# ============================================================
# 6. LOAD MODEL METADATA
# ============================================================

def get_model_metadata():

    if not METADATA_PATH.exists():
        return {
            "note": (
                "Model metadata not found. "
                "Run the recommendation model training notebook."
            )
        }

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return metadata


# ============================================================
# 7. CHECK MODEL STATUS
# ============================================================

def get_model_status():

    return {
        "model_exists": MODEL_PATH.exists(),
        "metadata_exists": METADATA_PATH.exists(),
        "dataset_exists": DATA_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "metadata_path": str(METADATA_PATH),
        "dataset_path": str(DATA_PATH),
        "total_features": len(FEATURE_COLUMNS)
    }


# ============================================================
# 8. TEST THE MODEL PACKAGE
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TRUSTWORTHY AI TRAVEL PLANNER")
    print("MODEL PACKAGE TEST")
    print("=" * 60)

    try:

        print("\n1. Checking model status...")

        status = get_model_status()

        for key, value in status.items():
            print(f"{key}: {value}")

        print("\n2. Loading trained model...")

        model = load_model()

        print("Model loaded successfully.")

        print("\n3. Loading destination dataset...")

        df = load_destination_data()

        print(f"Dataset loaded: {len(df)} records.")

        print("\n4. Testing prediction generation...")

        sample_data = df[FEATURE_COLUMNS].head(5)

        predictions = predict_suitability(sample_data)

        print(predictions[["predicted_suitability_score"]])

        print("\n5. Testing top recommendations...")

        recommendations = get_recommendations(top_n=5)

        print(recommendations)

        print("\n6. Loading model metadata...")

        metadata = get_model_metadata()

        print(json.dumps(metadata, indent=4))

        print("\n" + "=" * 60)
        print("MODEL PACKAGE TEST COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except Exception as error:

        print("\nMODEL PACKAGE TEST FAILED")
        print(f"Error: {error}")
