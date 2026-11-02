
from src.itinerary_engine import (
    generate_itinerary,
    save_daily_summary
)

print("Testing Travel Itinerary Generation Module")

itinerary = generate_itinerary(
    days=3,
    state=None,
    budget=None,
    daily_hours=8,
    max_destinations_per_day=3,
    start_time="09:00"
)

print("\nGenerated 3-Day Itinerary:")
print(itinerary.to_string(index=False))

summary = save_daily_summary(itinerary)

print("\nDaily Itinerary Summary:")
print(summary.to_string(index=False))

print("\nItinerary Test Completed!")
