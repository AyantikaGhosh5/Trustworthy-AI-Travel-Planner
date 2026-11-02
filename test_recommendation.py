from src.recommendation_engine import get_recommendations, get_model_metadata

print("Testing Improved Travel Recommendation Engine")

print("\\nModel metadata:")
print(get_model_metadata())

recommendations = get_recommendations(
    state=None, category=None, budget=None, best_month=None, top_n=10
)

print("\\nTop 10 Recommended Destinations:")
if recommendations.empty:
    print("No destinations matched the selected filters.")
else:
    print(recommendations.to_string(index=False))

print("\\nRecommendation Engine Test Completed!")
