
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Required project files
required_files = [
    "README_ML.md",

    "models/recommendation_model.pkl",
    "models/recommendation_model_metadata.json",

    "data/raw/All_India_Travel_Dataset_Merged.xlsx",
    "data/processed/destination_features.csv",
    "data/processed/validated_recommendations.csv",

    "src/recommendation_engine.py",
    "src/explainability.py",
    "src/trust_validation.py",
    "src/itinerary_engine.py",
    "src/expense_estimator.py",
    "src/model_testing.py",
    "src/model_package.py",

    "notebooks/01_data_inspection.ipynb",
    "notebooks/02_data_preprocessing.ipynb",
    "notebooks/03_feature_engineering.ipynb",
    "notebooks/04_recommendation_model.ipynb",
    "notebooks/05_shap_explainability.ipynb",
    "notebooks/06_trust_validation.ipynb",
    "notebooks/07_itinerary_generation.ipynb",
    "notebooks/08_expense_estimation.ipynb",
]

# Expected directories
required_directories = [
    "data",
    "data/raw",
    "data/processed",
    "models",
    "notebooks",
    "src",
    "tests",
]

print("=" * 65)
print("TRUSTWORTHY AI TRAVEL PLANNER")
print("FINAL ML PROJECT STRUCTURE VERIFICATION")
print("=" * 65)

print("\nCHECKING DIRECTORIES")
print("-" * 65)

directory_pass = 0
directory_fail = 0

for directory in required_directories:
    path = BASE_DIR / directory

    if path.is_dir():
        print(f"[PASS] {directory}")
        directory_pass += 1
    else:
        print(f"[MISSING] {directory}")
        directory_fail += 1

print("\nCHECKING REQUIRED FILES")
print("-" * 65)

file_pass = 0
file_fail = 0

for filename in required_files:
    path = BASE_DIR / filename

    if path.is_file():
        print(f"[PASS] {filename}")
        file_pass += 1
    else:
        print(f"[MISSING] {filename}")
        file_fail += 1

print("\nCHECKING GENERATED REPORTS")
print("-" * 65)

generated_files = [
    "data/processed/shap/shap_feature_importance.csv",
    "data/processed/trust_reports/trust_validation_report.csv",
    "data/processed/model_testing/model_predictions.csv",
    "data/processed/model_testing/model_testing_report.csv",
    "data/processed/model_testing/model_testing_summary.json",
    "data/processed/generated_itinerary.csv",
    "data/processed/daily_itinerary_summary.csv",
]

report_pass = 0
report_missing = 0

for filename in generated_files:
    path = BASE_DIR / filename

    if path.is_file():
        print(f"[PASS] {filename}")
        report_pass += 1
    else:
        print(f"[NOT FOUND] {filename}")
        report_missing += 1

print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

print(f"Directories found: {directory_pass}/{len(required_directories)}")
print(f"Required files found: {file_pass}/{len(required_files)}")
print(f"Generated reports found: {report_pass}/{len(generated_files)}")

print(f"\nMissing directories: {directory_fail}")
print(f"Missing required files: {file_fail}")
print(f"Generated reports not found: {report_missing}")

if directory_fail == 0 and file_fail == 0:
    print("\n[PASS] REQUIRED ML PROJECT STRUCTURE VERIFIED")
else:
    print("\n[WARNING] SOME REQUIRED FILES OR DIRECTORIES ARE MISSING")

print("\nVerification completed.")
