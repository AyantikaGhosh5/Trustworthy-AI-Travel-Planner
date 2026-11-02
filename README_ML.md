# Trustworthy AI Travel Planner
## Machine Learning Module Documentation

### 1. Project Overview

The Trustworthy AI Travel Planner is an AI-based travel recommendation system designed to help users identify suitable travel destinations based on factors such as budget, location, destination category, weather conditions, hotel prices, transport costs, and destination ratings.

The machine learning module generates destination suitability scores and ranks destinations to support personalized travel planning.

The project also incorporates explainable AI, data validation, itinerary generation, and expense estimation to improve transparency and reliability.

### 2. Machine Learning Objectives

The main objectives of the ML module are:

- Recommend suitable travel destinations.
- Predict destination suitability scores.
- Consider budget, weather, popularity, ratings, and travel conditions.
- Explain model predictions using SHAP.
- Validate recommendation data and model outputs.
- Generate travel itineraries.
- Estimate approximate trip expenses.
- Provide reusable Python functions for backend integration.

### 3. Dataset Description

**Dataset name:** All_India_Travel_Dataset_Merged.xlsx

The project uses an Excel workbook containing multiple sheets:

| Sheet | Records |
|---|---:|
| Master_Table | 557 |
| North_Tour_Packages_Original | 34 |
| Destination | 523 |
| Attraction | 523 |
| Hotel | 523 |
| Transport | 523 |
| Weather | 6,276 |
| User | 18 |
| Recommendation | 523 |
| Feedback | 18 |
| Data_Provenance | 31 |

The selected dataset was processed to create destination features for machine learning.

**Processed dataset:** `data/processed/destination_features.csv`

The processed dataset contains 6,276 records and 32 columns.

### 4. Data Preprocessing and Feature Engineering

Data preprocessing prepares the raw dataset for machine learning.

The major operations include:

- Handling missing values.
- Cleaning and formatting dataset columns.
- Processing numerical and categorical features.
- Preparing destination, hotel, transport, and weather information.
- Creating additional features for better model input.
- Applying logarithmic transformations to selected cost-related features.

Feature engineering includes:

- Hotel price logarithm.
- Transport cost logarithm.
- Entry fee logarithm.
- Weather suitability score.
- Rain risk score.

### 5. Recommendation Model

**Algorithm:** Random Forest Regressor

The recommendation model predicts a suitability score between 0 and 100.

The model uses 27 input features.

**Numerical features:**

- Average budget
- Popularity score
- Destination rating
- Entry fee
- Duration
- Hotel price
- Hotel rating
- Distance
- Travel time
- Transport cost
- Reliability score
- Month
- Temperature
- Rain probability
- Weather score
- Rain risk score
- Hotel price logarithm
- Transport cost logarithm
- Entry fee logarithm

**Categorical features:**

- State
- District
- Best month
- Category
- Crowd level
- Transport mode
- Traffic
- Condition

**Model configuration:**

| Parameter | Value |
|---|---:|
| Algorithm | Random Forest Regressor |
| Number of estimators | 300 |
| Maximum depth | 15 |
| Minimum samples per leaf | 2 |
| Random state | 42 |
| Model version | 2.0 |

### 6. Model Training and Evaluation

The dataset was divided into training and testing sets using destination-based group splitting.

| Description | Records |
|---|---:|
| Training records | 5,016 |
| Testing records | 1,260 |
| Training destinations | 418 |
| Testing destinations | 105 |

**Evaluation results:**

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.9716 |
| Root Mean Squared Error (RMSE) | 1.2435 |
| R-squared (R²) | 0.9376 |

These metrics measure how closely the model approximates its defined suitability-score target.

**Important methodology note:** The model approximates a manually defined suitability scoring formula. It is not trained on verified real tourist preference or satisfaction labels. Therefore, these evaluation metrics should not be interpreted as real-world recommendation accuracy or tourist satisfaction.

### 7. Explainable AI Using SHAP

SHAP (SHapley Additive exPlanations) is used to understand how different input features influence model predictions.

The explainability module provides:

- Global feature importance.
- SHAP summary plot.
- SHAP bar plot.
- Individual destination explanations.
- Destination-level waterfall plot.

The analysis helps identify which features contribute positively or negatively to the model's predicted suitability score.

SHAP explains the model's behaviour; it does not establish that the underlying dataset values are correct or that a destination is genuinely preferred by tourists.

### 8. Trust Validation

A separate trust validation module checks the quality and consistency of recommendation data.

The validation process includes:

- Required column validation.
- Missing destination ID checks.
- Duplicate record checks.
- Missing value reporting.
- Numerical range validation.
- Prediction score validation.
- Destination ID consistency checks.

The latest validation run checked 6,276 feature records and 6,276 recommendation records.

No exact duplicate rows, missing destination IDs, invalid predicted scores, or unmatched recommendation destination IDs were reported.

Detailed reports are saved in:

`data/processed/trust_reports/`

### 9. Itinerary Generation

The itinerary generation module creates a day-wise travel plan using recommended destinations.

Its functions include:

- Filtering destinations by state.
- Applying budget constraints.
- Ranking destinations by suitability score.
- Selecting destinations for each day.
- Considering destination visiting duration.
- Generating daily itinerary summaries.

Generated files:

- `generated_itinerary.csv`
- `daily_itinerary_summary.csv`

The current module does not perform live route optimization or verify real-time road conditions.

### 10. Expense Estimation

The expense estimation module calculates an approximate trip budget.

It considers:

- Hotel accommodation.
- Transport cost estimates.
- Destination entry fees.
- Food expenses.
- Miscellaneous expenses.
- Contingency amount.

The module also compares estimated expenses with the user's specified budget.

Generated files:

- `expense_breakdown.csv`
- `expense_summary.csv`
- `estimation details JSON`

These are estimates based on available dataset values and user-provided assumptions. They are not live booking prices or guaranteed travel costs.

### 11. Model Testing and Evaluation

The model testing module performs eight tests.

| Test | Result |
|---|---|
| Model Loading | PASS |
| Dataset Loading | PASS |
| Feature Validation | PASS |
| Missing Feature Handling | PASS |
| Prediction Generation | PASS |
| Prediction Consistency | PASS |
| Prediction Score Boundaries | PASS |
| Unseen Category Handling | PASS |

**Testing summary:**

- Total tests: 8
- Passed: 8
- Failed: 0
- Skipped: 0

The model generated 6,276 predictions during testing.

Prediction statistics:

| Statistic | Value |
|---|---:|
| Minimum score | 40.0734 |
| Maximum score | 65.1483 |
| Average score | 56.0084 |
| Standard deviation | 4.9673 |

### 12. Machine Learning Project Structure

```text
Trustworthy-AI-Travel-Planner/
│
├── data/
│   ├── raw/
│   │   └── All_India_Travel_Dataset_Merged.xlsx
│   │
│   └── processed/
│       ├── travel_data_cleaned.xlsx
│       ├── destination_features.csv
│       ├── validated_recommendations.csv
│       ├── generated_itinerary.csv
│       ├── daily_itinerary_summary.csv
│       ├── expense_breakdown.csv
│       ├── expense_summary.csv
│       ├── shap/
│       ├── trust_reports/
│       ├── model_testing/
│       └── expense_reports/
│
├── models/
│   ├── recommendation_model.pkl
│   └── recommendation_model_metadata.json
│
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_recommendation_model.ipynb
│   ├── 05_shap_explainability.ipynb
│   ├── 06_trust_validation.ipynb
│   ├── 07_itinerary_generation.ipynb
│   └── 08_expense_estimation.ipynb
│
├── src/
│   ├── recommendation_engine.py
│   ├── explainability.py
│   ├── trust_validation.py
│   ├── itinerary_engine.py
│   ├── expense_estimator.py
│   ├── model_testing.py
│   └── model_package.py
│
├── tests/
├── README_ML.md
└── .gitignore
```

### 13. Model Package Usage

The reusable Python interface is available in:

`src/model_package.py`

It provides the following functions:

| Function | Description |
|---|---|
| `load_model()` | Loads the trained ML model. |
| `load_destination_data()` | Loads processed destination data. |
| `validate_input()` | Validates the required model features. |
| `predict_suitability()` | Generates suitability predictions. |
| `get_recommendations()` | Returns ranked destination recommendations. |
| `get_model_metadata()` | Retrieves model training information. |
| `get_model_status()` | Checks model and dataset availability. |

**Example usage:**

```python
from src.model_package import get_recommendations

recommendations = get_recommendations(
    state="Nagaland",
    budget=10000,
    top_n=5
)

print(recommendations)
```

The backend application can call these Python functions through an integration layer developed by the backend team.

### 14. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Joblib
- Jupyter Notebook
- Excel and CSV datasets

### 15. Limitations and Future Improvements

**Current limitations:**

1. The recommendation model approximates a manually defined suitability formula rather than learning actual tourist preferences.
2. User and feedback records are limited.
3. Some hotel, transport, and weather information is estimated or seeded rather than live verified.
4. Expense estimation uses dataset-based assumptions.
5. The current itinerary generator does not optimize real-world travel routes.
6. Real-time weather, hotel availability, and transport prices are not verified.

**Future improvements:**

- Collect genuine tourist feedback and preference data.
- Integrate real-time weather information.
- Integrate verified hotel and transport pricing.
- Introduce route optimization.
- Improve personalized recommendations using real user interactions.
- Continuously evaluate the model using real-world outcomes.

### 16. Conclusion

The machine learning module of the Trustworthy AI Travel Planner provides destination suitability prediction, recommendation ranking, explainability, trust validation, itinerary generation, and expense estimation.

The system combines machine learning with explainable AI and validation techniques to make travel recommendations more transparent and understandable.

The reusable model package provides a foundation for integration with the project's backend application.