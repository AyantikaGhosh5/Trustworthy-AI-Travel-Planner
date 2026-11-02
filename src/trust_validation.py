
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed" / "destination_features.csv"
)

RECOMMENDATIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "validated_recommendations.csv"
)

REPORT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "trust_reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. VALIDATION CONFIGURATION
# ---------------------------------------------------------

NUMERICAL_RANGES = {
    "rating": (0, 5),
    "rating_hotel": (0, 5),
    "popularity_score": (0, 100),
    "weather_score": (0, 100),
    "reliability_score": (0, 100),
    "rain_probability_pct": (0, 100),
    "rain_risk_score": (0, 100),
    "average_budget_inr": (0, None),
    "entry_fee_inr": (0, None),
    "duration_hours": (0, None),
    "price_per_night_inr": (0, None),
    "distance_km": (0, None),
    "travel_time_hours": (0, None),
    "cost_inr": (0, None),
    "temperature_c": (-20, 60),
    "month": (1, 12),
    "predicted_suitability_score": (0, 100),
}

REQUIRED_FEATURE_COLUMNS = [
    "destination_id",
    "state",
    "district",
    "category",
    "rating",
]

REQUIRED_RECOMMENDATION_COLUMNS = [
    "destination_id",
    "predicted_suitability_score",
]


# ---------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------

def load_data():
    """Load the processed feature and recommendation datasets."""

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found:\n{FEATURES_PATH}"
        )

    if not RECOMMENDATIONS_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation dataset not found:\n"
            f"{RECOMMENDATIONS_PATH}"
        )

    features = pd.read_csv(FEATURES_PATH)
    recommendations = pd.read_csv(RECOMMENDATIONS_PATH)

    print("Datasets loaded successfully.")
    print(f"Feature records: {len(features)}")
    print(f"Recommendation records: {len(recommendations)}")

    return features, recommendations


# ---------------------------------------------------------
# 4. REQUIRED COLUMN VALIDATION
# ---------------------------------------------------------

def validate_required_columns(data, required_columns, dataset_name):
    """Check whether important columns exist."""

    results = []

    for column in required_columns:
        passed = column in data.columns

        results.append({
            "dataset": dataset_name,
            "check": f"Required column: {column}",
            "status": "PASS" if passed else "FAIL",
            "details": (
                "Column exists"
                if passed
                else "Required column is missing"
            ),
        })

    return results


# ---------------------------------------------------------
# 5. MISSING VALUE ANALYSIS
# ---------------------------------------------------------

def check_missing_values(data, dataset_name):
    """Generate a missing-value report for every column."""

    report = []

    for column in data.columns:
        missing_count = int(data[column].isna().sum())
        total_count = len(data)

        missing_percentage = (
            (missing_count / total_count) * 100
            if total_count > 0
            else 0
        )

        report.append({
            "dataset": dataset_name,
            "column": column,
            "missing_count": missing_count,
            "total_records": total_count,
            "missing_percentage": round(missing_percentage, 2),
            "status": (
                "PASS" if missing_count == 0 else "REVIEW"
            ),
        })

    return pd.DataFrame(report)


# ---------------------------------------------------------
# 6. DUPLICATE RECORD VALIDATION
# ---------------------------------------------------------

def check_duplicates(data, dataset_name):
    """Check exact duplicate rows without treating monthly
    weather records as duplicates merely because they share
    the same destination ID.
    """

    duplicate_count = int(data.duplicated().sum())

    return {
        "dataset": dataset_name,
        "check": "Exact duplicate records",
        "status": "PASS" if duplicate_count == 0 else "REVIEW",
        "details": f"{duplicate_count} exact duplicate rows found",
    }


# ---------------------------------------------------------
# 7. NUMERICAL RANGE VALIDATION
# ---------------------------------------------------------

def check_numerical_ranges(data, dataset_name):
    """Check numerical columns against configured ranges."""

    report = []

    for column, (minimum, maximum) in NUMERICAL_RANGES.items():

        if column not in data.columns:
            continue

        numeric_values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        invalid_conversion = (
            data[column].notna() & numeric_values.isna()
        )

        invalid_range = pd.Series(
            False,
            index=data.index
        )

        if minimum is not None:
            invalid_range |= numeric_values < minimum

        if maximum is not None:
            invalid_range |= numeric_values > maximum

        invalid_mask = invalid_conversion | invalid_range
        invalid_count = int(invalid_mask.sum())

        report.append({
            "dataset": dataset_name,
            "column": column,
            "minimum_allowed": minimum,
            "maximum_allowed": maximum,
            "invalid_count": invalid_count,
            "status": (
                "PASS" if invalid_count == 0 else "FAIL"
            ),
        })

    return pd.DataFrame(report)


# ---------------------------------------------------------
# 8. DESTINATION ID VALIDATION
# ---------------------------------------------------------

def check_destination_ids(data, dataset_name):
    """Check for missing destination identifiers."""

    if "destination_id" not in data.columns:
        return {
            "dataset": dataset_name,
            "check": "Destination ID",
            "status": "FAIL",
            "details": "destination_id column is missing",
        }

    missing_ids = int(data["destination_id"].isna().sum())

    return {
        "dataset": dataset_name,
        "check": "Missing destination IDs",
        "status": "PASS" if missing_ids == 0 else "FAIL",
        "details": f"{missing_ids} records have missing destination IDs",
    }


# ---------------------------------------------------------
# 9. RECOMMENDATION SCORE VALIDATION
# ---------------------------------------------------------

def check_recommendation_scores(recommendations):
    """Validate predicted recommendation scores."""

    if "predicted_suitability_score" not in recommendations.columns:
        return {
            "dataset": "recommendations",
            "check": "Recommendation score validation",
            "status": "FAIL",
            "details": (
                "predicted_suitability_score column is missing"
            ),
        }

    scores = pd.to_numeric(
        recommendations["predicted_suitability_score"],
        errors="coerce"
    )

    invalid_scores = (
        scores.isna()
        | (scores < 0)
        | (scores > 100)
    )

    invalid_count = int(invalid_scores.sum())

    return {
        "dataset": "recommendations",
        "check": "Recommendation scores between 0 and 100",
        "status": "PASS" if invalid_count == 0 else "FAIL",
        "details": (
            f"{invalid_count} invalid scores out of "
            f"{len(recommendations)} records"
        ),
    }


# ---------------------------------------------------------
# 10. RECOMMENDATION COVERAGE VALIDATION
# ---------------------------------------------------------

def check_recommendation_coverage(features, recommendations):
    """Check whether recommendation destination IDs exist
    in the feature dataset.
    """

    if (
        "destination_id" not in features.columns
        or "destination_id" not in recommendations.columns
    ):
        return {
            "dataset": "recommendations",
            "check": "Destination coverage",
            "status": "FAIL",
            "details": "destination_id is missing from one dataset",
        }

    feature_ids = set(
        features["destination_id"].dropna().astype(str)
    )

    recommendation_ids = set(
        recommendations["destination_id"].dropna().astype(str)
    )

    unknown_ids = recommendation_ids - feature_ids

    return {
        "dataset": "recommendations",
        "check": "Destination coverage",
        "status": "PASS" if len(unknown_ids) == 0 else "REVIEW",
        "details": (
            f"{len(unknown_ids)} recommendation destination IDs "
            "were not found in the feature dataset"
        ),
    }


# ---------------------------------------------------------
# 11. GENERATE OVERALL TRUST REPORT
# ---------------------------------------------------------

def generate_trust_report(features, recommendations):

    validation_results = []

    # Required columns
    validation_results.extend(
        validate_required_columns(
            features,
            REQUIRED_FEATURE_COLUMNS,
            "features"
        )
    )

    validation_results.extend(
        validate_required_columns(
            recommendations,
            REQUIRED_RECOMMENDATION_COLUMNS,
            "recommendations"
        )
    )

    # Duplicate checks
    validation_results.append(
        check_duplicates(features, "features")
    )

    validation_results.append(
        check_duplicates(recommendations, "recommendations")
    )

    # Destination ID checks
    validation_results.append(
        check_destination_ids(features, "features")
    )

    validation_results.append(
        check_destination_ids(recommendations, "recommendations")
    )

    # Recommendation score checks
    validation_results.append(
        check_recommendation_scores(recommendations)
    )

    # Coverage checks
    validation_results.append(
        check_recommendation_coverage(
            features,
            recommendations
        )
    )

    trust_report = pd.DataFrame(validation_results)

    return trust_report


# ---------------------------------------------------------
# 12. SAVE REPORTS
# ---------------------------------------------------------

def save_reports(
    missing_report,
    numerical_report,
    trust_report
):

    missing_path = REPORT_DIR / "missing_values_report.csv"
    numerical_path = REPORT_DIR / "numerical_validation_report.csv"
    trust_path = REPORT_DIR / "trust_validation_report.csv"

    missing_report.to_csv(missing_path, index=False)
    numerical_report.to_csv(numerical_path, index=False)
    trust_report.to_csv(trust_path, index=False)

    # Create a summary file
    summary = {
        "project": "Trustworthy AI Travel Planner",
        "generated_at": datetime.now().isoformat(),
        "missing_value_columns_reviewed": len(missing_report),
        "numerical_checks_performed": len(numerical_report),
        "trust_checks_performed": len(trust_report),
        "trust_checks_passed": int(
            (trust_report["status"] == "PASS").sum()
        ),
        "trust_checks_failed": int(
            (trust_report["status"] == "FAIL").sum()
        ),
        "trust_checks_needing_review": int(
            (trust_report["status"] == "REVIEW").sum()
        ),
        "important_limitation": (
            "Passing these checks does not prove that destination, "
            "hotel, transport, or weather information is factually "
            "accurate or live. Source verification is still required."
        ),
    }

    summary_path = REPORT_DIR / "trust_validation_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nReports saved successfully:")
    print(missing_path)
    print(numerical_path)
    print(trust_path)
    print(summary_path)


# ---------------------------------------------------------
# 13. MAIN EXECUTION
# ---------------------------------------------------------

def run_validation():

    print("=" * 60)
    print("TRUSTWORTHY AI TRAVEL PLANNER")
    print("DATA TRUST AND VALIDATION")
    print("=" * 60)

    features, recommendations = load_data()

    print("\nChecking missing values...")

    missing_features = check_missing_values(
        features,
        "features"
    )

    missing_recommendations = check_missing_values(
        recommendations,
        "recommendations"
    )

    missing_report = pd.concat(
        [missing_features, missing_recommendations],
        ignore_index=True
    )

    print("\nChecking numerical ranges...")

    numerical_features = check_numerical_ranges(
        features,
        "features"
    )

    numerical_recommendations = check_numerical_ranges(
        recommendations,
        "recommendations"
    )

    numerical_report = pd.concat(
        [numerical_features, numerical_recommendations],
        ignore_index=True
    )

    print("\nRunning overall trust checks...")

    trust_report = generate_trust_report(
        features,
        recommendations
    )

    print("\nOVERALL TRUST VALIDATION RESULTS")
    print("-" * 60)
    print(trust_report.to_string(index=False))

    print("\nNUMERICAL VALIDATION RESULTS")
    print("-" * 60)

    if not numerical_report.empty:
        print(numerical_report.to_string(index=False))
    else:
        print("No configured numerical columns were found.")

    save_reports(
        missing_report,
        numerical_report,
        trust_report
    )

    print("\nVALIDATION COMPLETED")
    print("=" * 60)


# ---------------------------------------------------------
# 14. RUN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":
    run_validation()
