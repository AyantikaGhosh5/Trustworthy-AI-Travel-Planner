
"""
SHAP Explainability Module
Trustworthy AI Travel Planner

This module:
1. Loads the trained recommendation pipeline.
2. Loads destination feature data.
3. Selects the exact features used during model training.
4. Calculates global SHAP feature importance.
5. Explains an individual destination's predicted score.
6. Saves CSV reports and SHAP visualizations.

Important:
SHAP explains how the model produced a score. It does not prove
that the input data or recommendation is factually correct.
"""

from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "recommendation_model.pkl"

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
    / "shap"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODEL AND DATA
# --------------------------------------------------

def load_model_and_data():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Train the recommendation model first."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_PATH}\n"
            "Run the feature engineering notebook first."
        )

    pipeline = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)

    if "destination_id" not in data.columns:
        raise ValueError(
            "The feature dataset must contain destination_id."
        )

    if not hasattr(pipeline, "named_steps"):
        raise TypeError(
            "The saved model is not a scikit-learn Pipeline. "
            "Check how recommendation_model.pkl was saved."
        )

    if len(pipeline.named_steps) < 2:
        raise ValueError(
            "The model pipeline must contain a preprocessor "
            "and a trained prediction model."
        )

    print("\nModel and dataset loaded successfully.")
    print(f"Dataset records: {len(data)}")

    return pipeline, data


# --------------------------------------------------
# 3. GET PREPROCESSOR AND TRAINED MODEL
# --------------------------------------------------

def get_pipeline_components(pipeline):

    step_names = list(pipeline.named_steps.keys())

    preprocessor = pipeline.named_steps[step_names[-2]]
    trained_model = pipeline.named_steps[step_names[-1]]

    if not hasattr(trained_model, "predict"):
        raise TypeError(
            "The final pipeline step does not support prediction."
        )

    return preprocessor, trained_model


# --------------------------------------------------
# 4. SELECT EXACT MODEL INPUT FEATURES
# --------------------------------------------------

def get_model_input(data, preprocessor):

    if not hasattr(preprocessor, "feature_names_in_"):
        raise AttributeError(
            "The preprocessor does not contain feature_names_in_. "
            "Check whether the model was trained using a pandas DataFrame."
        )

    expected_columns = list(
        preprocessor.feature_names_in_
    )

    missing_columns = [
        column
        for column in expected_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "The dataset is missing required model features:\n"
            f"{missing_columns}"
        )

    # Keep only the original model features in training order.
    model_input = data.loc[:, expected_columns].copy()

    return model_input


# --------------------------------------------------
# 5. TRANSFORM FEATURES
# --------------------------------------------------

def transform_features(pipeline, data):

    preprocessor, trained_model = get_pipeline_components(
        pipeline
    )

    # Ensure that only the model's training features are used.
    model_input = get_model_input(
        data,
        preprocessor
    )

    # Apply the fitted preprocessing pipeline.
    transformed_data = preprocessor.transform(model_input)

    # Convert sparse matrix to dense array for SHAP.
    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    transformed_data = np.asarray(transformed_data)

    # Get feature names after preprocessing.
    try:
        feature_names = preprocessor.get_feature_names_out()
        feature_names = [
            str(name)
            for name in feature_names
        ]

    except Exception:
        feature_names = [
            f"feature_{i}"
            for i in range(transformed_data.shape[1])
        ]

    if len(feature_names) != transformed_data.shape[1]:
        feature_names = [
            f"feature_{i}"
            for i in range(transformed_data.shape[1])
        ]

    return (
        transformed_data,
        feature_names,
        trained_model
    )


# --------------------------------------------------
# 6. CALCULATE SHAP VALUES
# --------------------------------------------------

def calculate_shap_values(
    trained_model,
    transformed_data,
    max_samples=1000
):

    if len(transformed_data) == 0:
        raise ValueError(
            "No rows are available for SHAP analysis."
        )

    # Select a reproducible random sample.
    sample_size = min(
        max_samples,
        len(transformed_data)
    )

    rng = np.random.default_rng(42)

    sample_indices = rng.choice(
        len(transformed_data),
        size=sample_size,
        replace=False
    )

    sample_data = transformed_data[sample_indices]

    print("\nCreating SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(trained_model)

    print(
        f"Calculating SHAP values for {sample_size} records..."
    )

    shap_values = explainer.shap_values(sample_data)

    # Handle SHAP output formats from different versions.
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    # Handle output with an additional output dimension.
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    if shap_values.ndim != 2:
        raise ValueError(
            "Unexpected SHAP output shape: "
            f"{shap_values.shape}"
        )

    if shap_values.shape[1] != sample_data.shape[1]:
        raise ValueError(
            "SHAP feature count does not match transformed data."
        )

    return explainer, sample_data, shap_values


# --------------------------------------------------
# 7. GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

def save_global_feature_importance(
    feature_names,
    shap_values
):

    importance_values = np.mean(
        np.abs(shap_values),
        axis=0
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap_value": importance_values
    })

    importance_df = importance_df.sort_values(
        by="mean_absolute_shap_value",
        ascending=False
    ).reset_index(drop=True)

    output_file = (
        OUTPUT_DIR
        / "shap_feature_importance.csv"
    )

    importance_df.to_csv(
        output_file,
        index=False
    )

    print("\nTop 10 important features:")

    print(
        importance_df.head(10).to_string(index=False)
    )

    print(
        f"\nFeature importance saved: {output_file}"
    )

    return importance_df


# --------------------------------------------------
# 8. SAVE GLOBAL SHAP GRAPHS
# --------------------------------------------------

def save_global_shap_plots(
    sample_data,
    feature_names,
    shap_values
):

    # SHAP summary plot.
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        sample_data,
        feature_names=feature_names,
        show=False,
        max_display=20
    )

    plt.title("SHAP Feature Impact Summary")
    plt.tight_layout()

    summary_path = (
        OUTPUT_DIR
        / "shap_summary_plot.png"
    )

    plt.savefig(
        summary_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP bar plot.
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        sample_data,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=20
    )

    plt.title("Global SHAP Feature Importance")
    plt.tight_layout()

    bar_path = (
        OUTPUT_DIR
        / "shap_bar_plot.png"
    )

    plt.savefig(
        bar_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP graphs saved:")
    print(summary_path)
    print(bar_path)


# --------------------------------------------------
# 9. SELECT A DESTINATION
# --------------------------------------------------

def select_destination(
    pipeline,
    data,
    destination_id
):

    matching_rows = data[
        data["destination_id"].astype(str)
        == str(destination_id)
    ].copy()

    if matching_rows.empty:

        available_ids = (
            data["destination_id"]
            .dropna()
            .astype(str)
            .unique()[:10]
        )

        raise ValueError(
            f"Destination ID '{destination_id}' was not found.\n"
            f"Example available IDs: {list(available_ids)}"
        )

    preprocessor, _ = get_pipeline_components(
        pipeline
    )

    model_input = get_model_input(
        matching_rows,
        preprocessor
    )

    # Predict scores using only the expected model features.
    predictions = pipeline.predict(model_input)

    matching_rows["predicted_suitability_score"] = predictions

    # If a destination has multiple monthly records,
    # select the record with the highest predicted score.
    selected_row = matching_rows.loc[
        matching_rows[
            "predicted_suitability_score"
        ].idxmax()
    ]

    return selected_row


# --------------------------------------------------
# 10. EXPLAIN ONE DESTINATION
# --------------------------------------------------

def explain_destination(
    pipeline,
    data,
    destination_id
):

    print(
        f"\nGenerating explanation for: {destination_id}"
    )

    selected_row = select_destination(
        pipeline,
        data,
        destination_id
    )

    preprocessor, trained_model = get_pipeline_components(
        pipeline
    )

    # Prepare the selected destination as one DataFrame row.
    model_input = pd.DataFrame(
        [selected_row]
    )

    # Transform using the same fitted preprocessing pipeline.
    (
        transformed_row,
        feature_names,
        trained_model
    ) = transform_features(
        pipeline,
        model_input
    )

    # Calculate SHAP values for this destination.
    explainer = shap.TreeExplainer(trained_model)

    individual_shap_values = explainer.shap_values(
        transformed_row
    )

    if isinstance(individual_shap_values, list):
        individual_shap_values = individual_shap_values[0]

    individual_shap_values = np.asarray(
        individual_shap_values
    )

    if individual_shap_values.ndim == 3:
        individual_shap_values = (
            individual_shap_values[:, :, 0]
        )

    individual_shap_values = (
        individual_shap_values.reshape(-1)
    )

    if len(individual_shap_values) != len(feature_names):
        raise ValueError(
            "SHAP values and feature names have different lengths."
        )

    # Build explanation table.
    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "feature_value": transformed_row.reshape(-1),
        "shap_value": individual_shap_values
    })

    explanation_df["impact"] = np.where(
        explanation_df["shap_value"] > 0,
        "Increases recommendation score",
        np.where(
            explanation_df["shap_value"] < 0,
            "Decreases recommendation score",
            "No meaningful impact"
        )
    )

    explanation_df["absolute_impact"] = (
        explanation_df["shap_value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        by="absolute_impact",
        ascending=False
    ).reset_index(drop=True)

    # Save individual explanation.
    safe_id = str(destination_id).replace("/", "_")

    csv_path = (
        OUTPUT_DIR
        / f"destination_explanation_{safe_id}.csv"
    )

    explanation_df.to_csv(
        csv_path,
        index=False
    )

    # Generate SHAP waterfall plot.
    base_value = np.asarray(
        explainer.expected_value
    ).reshape(-1)[0]

    explanation = shap.Explanation(
        values=individual_shap_values,
        base_values=base_value,
        data=transformed_row.reshape(-1),
        feature_names=feature_names
    )

    plt.figure(figsize=(12, 8))

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    waterfall_path = (
        OUTPUT_DIR
        / f"destination_waterfall_{safe_id}.png"
    )

    plt.savefig(
        waterfall_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Display result.
    print("\nDestination explanation:")

    print(f"Destination ID: {destination_id}")

    print(
        "Predicted suitability score: "
        f"{selected_row['predicted_suitability_score']:.2f}"
    )

    print("\nTop 10 contributing features:")

    print(
        explanation_df[
            [
                "feature",
                "shap_value",
                "impact"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nIndividual explanation saved:")
    print(csv_path)
    print(waterfall_path)

    return explanation_df


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

def run_explainability(
    destination_id="DST_A01"
):

    print("=" * 60)
    print("TRUSTWORTHY AI TRAVEL PLANNER")
    print("SHAP EXPLAINABILITY")
    print("=" * 60)

    pipeline, data = load_model_and_data()

    print(f"\nDataset records: {len(data)}")

    # Remove the identifier before transforming model features.
    model_data = data.drop(
        columns=["destination_id"],
        errors="ignore"
    )

    (
        transformed_data,
        feature_names,
        trained_model
    ) = transform_features(
        pipeline,
        model_data
    )

    print(
        f"Transformed feature count: {len(feature_names)}"
    )

    # Calculate global SHAP values.
    (
        explainer,
        sample_data,
        shap_values
    ) = calculate_shap_values(
        trained_model,
        transformed_data
    )

    # Save global feature importance.
    importance_df = save_global_feature_importance(
        feature_names,
        shap_values
    )

    # Save global SHAP visualizations.
    save_global_shap_plots(
        sample_data,
        feature_names,
        shap_values
    )

    # Explain one destination.
    individual_df = explain_destination(
        pipeline,
        data,
        destination_id
    )

    print("\n" + "=" * 60)
    print("SHAP EXPLAINABILITY COMPLETED")
    print("=" * 60)

    print(f"\nOutput folder: {OUTPUT_DIR}")

    return importance_df, individual_df


# --------------------------------------------------
# 12. RUN FROM TERMINAL
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Explain travel recommendations using SHAP."
    )

    parser.add_argument(
        "--destination-id",
        type=str,
        default="DST_A01",
        help="Destination ID to explain."
    )

    args = parser.parse_args()

    try:
        run_explainability(
            args.destination_id
        )

    except Exception as error:
        print("\nERROR:")
        print(error)
        raise
