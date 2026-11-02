
from src.trust_validation import run_trust_validation

print("Testing Trust Validation Module")

results = run_trust_validation()

print("\nDuplicate Check:")
print(results["duplicate_report"])

print("\nRecommendation Score Check:")
print(results["score_report"])

print("\nNumerical Validation:")
print(results["numerical_report"].to_string(index=False))

print("\nTrust Validation Summary:")
print(results["summary"].to_string(index=False))

print("\nTrust Validation Test Completed!")
