
"""
Model Testing and Evaluation
Trustworthy AI Travel Planner

Tests:
1. Model loading.
2. Dataset and feature validation.
3. Prediction generation.
4. Prediction consistency.
5. Missing feature handling.
6. Prediction score boundaries.
7. Unseen categorical value handling.

The model approximates a manually defined suitability formula.
These tests do not establish real tourist preference accuracy.
"""

from pathlib import Path
import json
import traceback

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "recommendation_model.pkl"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "destination_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_testing"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TEST RESULT STORAGE
# --------------------------------------------------

test_results = []


def record_test(
    test_name,
    status,
    details
):

    test_results.append({
        "test_name": test_name,
        "status": status,
        "details": str(details)
    })

    print(f"\n[{status}] {test_name}")
    print(details)


# --------------------------------------------------
# 3. LOAD MODEL AND DATASET
# --------------------------------------------------

def load_model_and_data():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)

    if not hasattr(model, "named_steps"):
        raise TypeError(
            "The saved model is not a scikit-learn Pipeline."
        )

    step_names = list(model.named_steps.keys())

    if len(step_names) < 2:
        raise ValueError(
            "The pipeline must contain a preprocessor "
            "and a prediction model."
        )

    preprocessor = model.named_steps[step_names[-2]]

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "Preprocessor does not contain training feature names."
        )

    feature_columns = list(
        preprocessor.feature_names_in_
    )

    return model, data, feature_columns


# --------------------------------------------------
# 4. VALIDATE INPUT FEATURES
# --------------------------------------------------

def validate_features(data, feature_columns):

    missing_columns = [
        column
        for column in feature_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Select only the features used during training.
    return data.loc[:, feature_columns].copy()


# --------------------------------------------------
# 5. TEST MODEL AND DATA LOADING
# --------------------------------------------------

def test_model_loading(model):

    try:
        if hasattr(model, "predict"):
            record_test(
                "Model Loading",
                "PASS",
                "Recommendation pipeline loaded successfully."
            )
            return True

        record_test(
            "Model Loading",
            "FAIL",
            "Loaded object does not support prediction."
        )
        return False

    except Exception as error:

        record_test(
            "Model Loading",
            "FAIL",
            error
        )
        return False


def test_dataset_loading(data):

    if data.empty:
        record_test(
            "Dataset Loading",
            "FAIL",
            "Dataset contains no records."
        )
        return False

    record_test(
        "Dataset Loading",
        "PASS",
        f"Successfully loaded {len(data)} records "
        f"and {len(data.columns)} columns."
    )

    return True


# --------------------------------------------------
# 6. TEST FEATURE VALIDATION
# --------------------------------------------------

def test_feature_validation(
    data,
    feature_columns
):

    try:
        model_input = validate_features(
            data,
            feature_columns
        )

        record_test(
            "Feature Validation",
            "PASS",
            f"All {len(feature_columns)} training features "
            "are available in the dataset."
        )

        return model_input

    except Exception as error:

        record_test(
            "Feature Validation",
            "FAIL",
            error
        )

        return None


# --------------------------------------------------
# 7. TEST MISSING FEATURE HANDLING
# --------------------------------------------------

def test_missing_feature_handling(
    model_input,
    feature_columns
):

    if model_input is None or model_input.empty:
        record_test(
            "Missing Feature Handling",
            "SKIP",
            "No valid model input available."
        )
        return

    try:

        incomplete_input = model_input.iloc[
            :1
        ].drop(
            columns=[feature_columns[0]]
        )

        try:
            validate_features(
                incomplete_input,
                feature_columns
            )

            record_test(
                "Missing Feature Handling",
                "FAIL",
                "The validation function did not reject "
                "a missing required feature."
            )

        except ValueError:
            record_test(
                "Missing Feature Handling",
                "PASS",
                "The validation function correctly rejected "
                "an input with a missing feature."
            )

    except Exception as error:

        record_test(
            "Missing Feature Handling",
            "FAIL",
            error
        )


# --------------------------------------------------
# 8. GENERATE PREDICTIONS
# --------------------------------------------------

def generate_predictions(
    model,
    model_input,
    data
):

    predictions = model.predict(model_input)

    predictions = np.asarray(
        predictions,
        dtype=float
    ).reshape(-1)

    if len(predictions) != len(data):
        raise ValueError(
            "Prediction count does not match dataset row count."
        )

    prediction_df = pd.DataFrame({
        "destination_id": (
            data["destination_id"].values
            if "destination_id" in data.columns
            else np.arange(len(data))
        ),
        "predicted_suitability_score": predictions
    })

    output_path = (
        OUTPUT_DIR
        / "model_predictions.csv"
    )

    prediction_df.to_csv(
        output_path,
        index=False
    )

    record_test(
        "Prediction Generation",
        "PASS",
        f"Generated {len(predictions)} predictions.\n"
        f"Saved to: {output_path}"
    )

    return predictions, prediction_df


# --------------------------------------------------
# 9. TEST PREDICTION CONSISTENCY
# --------------------------------------------------

def test_prediction_consistency(
    model,
    model_input
):

    try:

        sample = model_input.iloc[:20].copy()

        first_predictions = model.predict(sample)
        second_predictions = model.predict(sample)

        consistent = np.allclose(
            first_predictions,
            second_predictions,
            rtol=1e-7,
            atol=1e-7
        )

        if consistent:
            record_test(
                "Prediction Consistency",
                "PASS",
                "Repeated predictions for identical inputs "
                "produced consistent results."
            )

        else:
            record_test(
                "Prediction Consistency",
                "FAIL",
                "Repeated predictions produced different results."
            )

    except Exception as error:

        record_test(
            "Prediction Consistency",
            "FAIL",
            error
        )


# --------------------------------------------------
# 10. TEST PREDICTION SCORE BOUNDARIES
# --------------------------------------------------

def test_score_boundaries(predictions):

    if not np.all(np.isfinite(predictions)):

        record_test(
            "Prediction Score Boundaries",
            "FAIL",
            "Predictions contain NaN or infinite values."
        )
        return

    minimum_score = float(np.min(predictions))
    maximum_score = float(np.max(predictions))

    valid_scores = np.all(
        (predictions >= 0)
        & (predictions <= 100)
    )

    if valid_scores:

        record_test(
            "Prediction Score Boundaries",
            "PASS",
            f"All scores are between 0 and 100.\n"
            f"Minimum score: {minimum_score:.2f}\n"
            f"Maximum score: {maximum_score:.2f}"
        )

    else:

        record_test(
            "Prediction Score Boundaries",
            "FAIL",
            f"Invalid score range.\n"
            f"Minimum score: {minimum_score:.2f}\n"
            f"Maximum score: {maximum_score:.2f}"
        )


# --------------------------------------------------
# 11. TEST UNSEEN CATEGORICAL VALUES
# --------------------------------------------------


def test_unseen_categories(
    model,
    data,
    model_input,
    feature_columns
):

    from sklearn.preprocessing import OneHotEncoder

    preprocessor = model.named_steps[
        list(model.named_steps.keys())[-2]
    ]

    categorical_columns = []
    categorical_encoders = []

    # Find OneHotEncoder inside the fitted ColumnTransformer.
    for transformer_name, transformer, columns in (
        preprocessor.transformers_
    ):

        if transformer_name == "remainder":
            continue

        encoder = None

        # The categorical transformer may be a Pipeline.
        if hasattr(transformer, "named_steps"):
            for step in transformer.named_steps.values():
                if isinstance(step, OneHotEncoder):
                    encoder = step
                    break

        elif isinstance(transformer, OneHotEncoder):
            encoder = transformer

        if encoder is None:
            continue

        if isinstance(columns, str):
            columns = [columns]
        else:
            columns = list(columns)

        for column, categories in zip(
            columns,
            encoder.categories_
        ):
            if column in feature_columns:
                categorical_columns.append(column)
                categorical_encoders.append(
                    (column, categories, encoder.handle_unknown)
                )

    if not categorical_columns:
        record_test(
            "Unseen Category Handling",
            "SKIP",
            "No fitted OneHotEncoder categorical columns were found."
        )
        return

    passed_columns = []
    failed_columns = []

    # Test one unseen value at a time.
    for column, categories, handle_unknown in categorical_encoders:

        test_input = model_input.iloc[:1].copy()

        # Create an unseen value compatible with the category type.
        if np.issubdtype(
            np.asarray(categories).dtype,
            np.number
        ):
            unseen_value = float(np.max(categories)) + 1
        else:
            unseen_value = "__UNSEEN_TEST_CATEGORY__"

        test_input[column] = unseen_value

        try:
            result = model.predict(test_input)

            if np.all(np.isfinite(result)):
                passed_columns.append(column)
            else:
                failed_columns.append(
                    f"{column}: non-finite prediction"
                )

        except Exception as error:
            failed_columns.append(
                f"{column}: {error}"
            )

    if not failed_columns:
        record_test(
            "Unseen Category Handling",
            "PASS",
            f"Successfully tested {len(passed_columns)} "
            "categorical columns with unseen values.\n"
            f"Columns: {passed_columns}"
        )
    else:
        record_test(
            "Unseen Category Handling",
            "FAIL",
            f"Passed columns: {passed_columns}\n"
            f"Failed columns: {failed_columns}"
        )
    

# --------------------------------------------------
# 12. SAVE TESTING REPORTS
# --------------------------------------------------

def save_testing_reports(
    predictions,
    prediction_df
):

    results_df = pd.DataFrame(test_results)

    report_path = (
        OUTPUT_DIR
        / "model_testing_report.csv"
    )

    results_df.to_csv(
        report_path,
        index=False
    )

    total_tests = len(results_df)

    passed = int(
        (results_df["status"] == "PASS").sum()
    )

    failed = int(
        (results_df["status"] == "FAIL").sum()
    )

    skipped = int(
        (results_df["status"] == "SKIP").sum()
    )

    summary = {
        "project": "Trustworthy AI Travel Planner",
        "testing_module": "Model Testing and Evaluation",
        "total_dataset_predictions": len(predictions),
        "total_tests": total_tests,
        "passed_tests": passed,
        "failed_tests": failed,
        "skipped_tests": skipped,
        "prediction_statistics": {
            "minimum_score": float(np.min(predictions)),
            "maximum_score": float(np.max(predictions)),
            "average_score": float(np.mean(predictions)),
            "standard_deviation": float(np.std(predictions))
        },
        "methodology_note": (
            "The Random Forest model approximates a manually "
            "defined suitability scoring formula. These tests "
            "check software and prediction behavior; they do not "
            "measure actual tourist satisfaction or preferences."
        )
    }

    summary_path = (
        OUTPUT_DIR
        / "model_testing_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("MODEL TESTING SUMMARY")
    print("=" * 60)

    print(f"Total tests: {total_tests}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Skipped: {skipped}")

    print("\nPrediction statistics:")

    for key, value in summary["prediction_statistics"].items():
        print(f"{key}: {value:.4f}")

    print("\nReports saved:")
    print(report_path)
    print(summary_path)


# --------------------------------------------------
# 13. MAIN EXECUTION
# --------------------------------------------------

def run_model_testing():

    print("=" * 60)
    print("TRUSTWORTHY AI TRAVEL PLANNER")
    print("MODEL TESTING AND EVALUATION")
    print("=" * 60)

    test_results.clear()

    try:

        # Load model and dataset.
        model, data, feature_columns = (
            load_model_and_data()
        )

        # Run loading tests.
        test_model_loading(model)
        test_dataset_loading(data)

        # Validate model features.
        model_input = test_feature_validation(
            data,
            feature_columns
        )

        if model_input is None:
            raise ValueError(
                "Feature validation failed. "
                "Cannot continue prediction tests."
            )

        # Test missing feature handling.
        test_missing_feature_handling(
            model_input,
            feature_columns
        )

        # Generate predictions.
        predictions, prediction_df = (
            generate_predictions(
                model,
                model_input,
                data
            )
        )

        # Test prediction consistency.
        test_prediction_consistency(
            model,
            model_input
        )

        # Test score range and finite values.
        test_score_boundaries(predictions)

        # Test unseen categorical values.
        test_unseen_categories(
            model,
            data,
            model_input,
            feature_columns
        )

        # Save reports.
        save_testing_reports(
            predictions,
            prediction_df
        )

        print("\nMODEL TESTING COMPLETED.")

    except Exception as error:

        print("\nMODEL TESTING ERROR:")
        print(error)

        traceback.print_exc()

        if test_results:
            pd.DataFrame(test_results).to_csv(
                OUTPUT_DIR / "model_testing_report.csv",
                index=False
            )

        raise


# --------------------------------------------------
# 14. RUN SCRIPT
# --------------------------------------------------

if __name__ == "__main__":

    run_model_testing()
