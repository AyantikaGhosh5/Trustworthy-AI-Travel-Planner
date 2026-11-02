
from src.explainability import (
    get_feature_importance,
    explain_single_destination,
    save_feature_importance
)

print("Testing SHAP Explainability Module")

# Test 1: Overall feature importance
importance = get_feature_importance(sample_size=100)

print("\nTop 10 Important Features:")
print(importance.head(10).to_string(index=False))


# Test 2: Explain one destination
result = explain_single_destination(destination_index=0)

print("\nDestination Information:")
print("Destination ID:", result["destination_id"])
print("State:", result["state"])

print("\nIndividual Destination Explanation:")
print(result["explanation"].head(10).to_string(index=False))


# Test 3: Save feature importance
output_path = save_feature_importance()

print("\nFeature importance saved at:")
print(output_path)

print("\nSHAP Explainability Test Completed!")
