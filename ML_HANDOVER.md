# ML Module Handover
## Trustworthy AI Travel Planner

### 1. Overview

This document explains the machine learning module and provides instructions for integrating it with the backend application.

The ML module is developed independently using Python. The backend team is responsible for creating the API and connecting it to the frontend.

### 2. Main Model Files

| File | Purpose |
|---|---|
| `models/recommendation_model.pkl` | Trained Random Forest model |
| `models/recommendation_model_metadata.json` | Model configuration and evaluation information |
| `data/processed/destination_features.csv` | Processed destination dataset |
| `src/model_package.py` | Main reusable ML interface |
| `src/recommendation_engine.py` | Recommendation engine |
| `src/explainability.py` | SHAP explainability |
| `src/trust_validation.py` | Data and prediction validation |
| `src/itinerary_engine.py` | Itinerary generation |
| `src/expense_estimator.py` | Expense estimation |
| `src/model_testing.py` | Model testing |

### 3. Main Integration Interface

The backend team should use:

`src/model_package.py`

Available functions:

- `get_recommendations()`
- `predict_suitability()`
- `validate_input()`
- `load_model()`
- `get_model_metadata()`
- `get_model_status()`

### 4. Recommendation Integration Example

The backend Python integration layer can call:

```python
from src.model_package import get_recommendations

recommendations = get_recommendations(
    state="Nagaland",
    budget=10000,
    top_n=5
)

result = recommendations.to_dict(
    orient="records"
)
```

The returned result contains destination information and predicted suitability scores.

### 5. Direct Prediction Example

For direct prediction, the backend must provide all 27 model input features.

```python
from src.model_package import predict_suitability

predictions = predict_suitability(input_data)

print(predictions)
```

The input must contain the required feature columns defined in `src/model_package.py`.

### 6. Required Python Libraries

The ML environment uses:

- pandas
- numpy
- scikit-learn
- joblib
- shap
- matplotlib
- seaborn
- openpyxl

The backend deployment environment should install the dependencies required by whichever ML functions it uses.

### 7. Important Integration Requirements

1. Keep the trained model file available in the deployment environment.
2. Keep `destination_features.csv` available because recommendation functions read this dataset.
3. Preserve the expected project directory structure.
4. Ensure the project root is accessible to Python imports.
5. Use the same feature names and preprocessing pipeline as the trained model.
6. Do not modify the model's input feature structure without retraining and testing it.
7. Convert returned pandas DataFrames into JSON-compatible records before sending API responses.

### 8. Model Evaluation

The trained model uses Random Forest Regression.

| Metric | Result |
|---|---:|
| MAE | 0.9716 |
| RMSE | 1.2435 |
| R² | 0.9376 |

The model approximates a manually defined suitability scoring formula. These metrics do not represent real-world tourist satisfaction or preference accuracy.

### 9. Testing Status

The model testing module completed eight tests successfully.

- Model loading: PASS
- Dataset loading: PASS
- Feature validation: PASS
- Missing feature handling: PASS
- Prediction generation: PASS
- Prediction consistency: PASS
- Prediction score boundaries: PASS
- Unseen category handling: PASS

### 10. Known Limitations

- Recommendations are based on a manually defined suitability formula.
- Real tourist preference labels are not available in sufficient quantity.
- Some dataset values are estimated or seeded.
- Hotel and transport prices are not live verified.
- The current itinerary module does not perform real-time route optimization.
- Expense estimation provides approximate costs, not guaranteed booking prices.

### 11. Backend Team Responsibility

The backend team should:

1. Create the API endpoints.
2. Connect API requests to the Python ML functions.
3. Handle user inputs and validation.
4. Convert ML outputs into JSON responses.
5. Connect the backend with the frontend.
6. Handle deployment and environment configuration.

The ML module itself does not contain a FastAPI server or backend API.

### 12. Conclusion

The machine learning module is organized into reusable Python components covering destination recommendations, explainability, trust validation, itinerary generation, expense estimation, and model testing.

The backend team can use the provided model package as the integration point for connecting machine learning functionality to the complete travel planner application.