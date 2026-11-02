
from pathlib import Path
from datetime import datetime, timedelta
import math

import pandas as pd
import numpy as np


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECOMMENDATIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_recommendations.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

ITINERARY_PATH = OUTPUT_DIR / "generated_itinerary.csv"
DAILY_SUMMARY_PATH = OUTPUT_DIR / "daily_itinerary_summary.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. DEFAULT SETTINGS
# =========================================================

DEFAULT_DAYS = 3
DEFAULT_DAILY_HOURS = 8
DEFAULT_MAX_DESTINATIONS_PER_DAY = 3
DEFAULT_START_TIME = "09:00"

REQUIRED_COLUMNS = [
    "destination_id",
    "state",
    "district",
    "category",
    "predicted_suitability_score",
]


# =========================================================
# 3. LOAD RECOMMENDATIONS
# =========================================================

def load_recommendations():

    if not RECOMMENDATIONS_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation file not found:\n"
            f"{RECOMMENDATIONS_PATH}"
        )

    data = pd.read_csv(RECOMMENDATIONS_PATH)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "The recommendation dataset is missing required "
            f"columns: {missing_columns}"
        )

    print("Recommendation dataset loaded.")
    print(f"Total records: {len(data)}")

    return data


# =========================================================
# 4. CLEAN AND PREPARE DATA
# =========================================================

def prepare_destinations(data):

    data = data.copy()

    # Convert numerical fields safely.
    numerical_columns = [
        "predicted_suitability_score",
        "duration_hours",
        "average_budget_inr",
        "rating",
        "popularity_score",
        "weather_score",
    ]

    for column in numerical_columns:

        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    # Remove records without essential destination information.
    data = data.dropna(
        subset=[
            "destination_id",
            "state",
            "predicted_suitability_score",
        ]
    )

    data["destination_id"] = (
        data["destination_id"].astype(str).str.strip()
    )

    data["state"] = data["state"].astype(str).str.strip()

    data = data[
        (data["destination_id"] != "")
        & (data["state"] != "")
    ]

    # Remove invalid recommendation scores.
    data = data[
        data["predicted_suitability_score"].between(0, 100)
    ]

    # Use the median destination duration when duration is missing.
    if "duration_hours" in data.columns:

        valid_durations = data.loc[
            data["duration_hours"] > 0,
            "duration_hours"
        ]

        if len(valid_durations) > 0:
            median_duration = valid_durations.median()
        else:
            median_duration = 2.0

        data["duration_hours"] = data[
            "duration_hours"
        ].fillna(median_duration)

        data.loc[
            data["duration_hours"] <= 0,
            "duration_hours"
        ] = median_duration

    else:
        data["duration_hours"] = 2.0

    # One destination may have multiple monthly weather records.
    # Keep its row with the highest recommendation score.
    data = data.sort_values(
        "predicted_suitability_score",
        ascending=False
    )

    data = data.drop_duplicates(
        subset=["destination_id"],
        keep="first"
    )

    data = data.reset_index(drop=True)

    print(f"Unique destinations available: {len(data)}")

    return data


# =========================================================
# 5. APPLY STATE AND BUDGET FILTERS
# =========================================================

def filter_destinations(data, state=None, budget=None):

    filtered = data.copy()

    if state:

        filtered = filtered[
            filtered["state"].str.casefold()
            == str(state).strip().casefold()
        ]

        if filtered.empty:
            raise ValueError(
                f"No destinations found for state: {state}"
            )

    if budget is not None:

        if budget < 0:
            raise ValueError("Budget cannot be negative.")

        if "average_budget_inr" not in filtered.columns:
            raise ValueError(
                "average_budget_inr is not available "
                "in the recommendation dataset."
            )

        filtered = filtered[
            filtered["average_budget_inr"].notna()
            & (filtered["average_budget_inr"] <= budget)
        ]

        if filtered.empty:
            raise ValueError(
                "No destinations satisfy the given "
                "per-destination budget limit."
            )

    return filtered


# =========================================================
# 6. SELECT THE MOST SUITABLE STATE
# =========================================================

def select_best_state(data):

    if data.empty:
        raise ValueError("No destinations available.")

    # Choose the state with the strongest average score
    # among its top three destinations.
    state_scores = []

    for state_name, group in data.groupby("state"):

        top_scores = (
            group["predicted_suitability_score"]
            .nlargest(3)
        )

        state_scores.append({
            "state": state_name,
            "average_score": top_scores.mean(),
            "destination_count": len(group),
        })

    state_scores = pd.DataFrame(state_scores)

    state_scores = state_scores.sort_values(
        by=["average_score", "destination_count"],
        ascending=[False, False]
    )

    selected_state = state_scores.iloc[0]["state"]

    return selected_state, state_scores


# =========================================================
# 7. CONVERT TIME TO DISPLAY FORMAT
# =========================================================

def format_time(total_minutes):

    hours = int(total_minutes // 60)
    minutes = int(total_minutes % 60)

    period = "AM" if hours < 12 else "PM"

    display_hour = hours % 12

    if display_hour == 0:
        display_hour = 12

    return f"{display_hour:02d}:{minutes:02d} {period}"


def parse_start_time(start_time):

    try:
        parsed = datetime.strptime(start_time, "%H:%M")
        return parsed.hour * 60 + parsed.minute

    except ValueError:
        raise ValueError(
            "Start time must be in HH:MM format, "
            "for example 09:00."
        )


# =========================================================
# 8. GENERATE DAILY ITINERARY
# =========================================================

def generate_itinerary(
    num_days=DEFAULT_DAYS,
    state=None,
    budget=None,
    daily_hours=DEFAULT_DAILY_HOURS,
    max_destinations_per_day=DEFAULT_MAX_DESTINATIONS_PER_DAY,
    start_time=DEFAULT_START_TIME,
    days=None,
):

    # Support the alternative argument name days.
    if days is not None:
        num_days = days

    if num_days <= 0:
        raise ValueError("Number of days must be greater than zero.")

    if daily_hours <= 0:
        raise ValueError("Daily visiting hours must be positive.")

    if max_destinations_per_day <= 0:
        raise ValueError(
            "Maximum destinations per day must be positive."
        )

    data = load_recommendations()

    data = prepare_destinations(data)

    data = filter_destinations(
        data,
        state=state,
        budget=budget
    )

    # If the user does not select a state, automatically
    # choose the strongest state based on recommendation scores.
    if state is None:

        selected_state, state_comparison = select_best_state(data)

        data = data[
            data["state"] == selected_state
        ].copy()

        print("\nAutomatically selected state:")
        print(selected_state)

        print("\nState selection comparison:")
        print(state_comparison.to_string(index=False))

    else:
        selected_state = state

    # Sort destinations by suitability score.
    data = data.sort_values(
        by="predicted_suitability_score",
        ascending=False
    ).reset_index(drop=True)

    start_minutes = parse_start_time(start_time)

    daily_limit_minutes = int(daily_hours * 60)

    itinerary_rows = []

    destination_index = 0

    # -----------------------------------------------------
    # Allocate destinations day by day.
    # -----------------------------------------------------

    for day in range(1, num_days + 1):

        current_minutes = start_minutes
        daily_destination_count = 0

        while (
            destination_index < len(data)
            and daily_destination_count
            < max_destinations_per_day
        ):

            destination = data.iloc[destination_index]

            duration_hours = float(
                destination["duration_hours"]
            )

            duration_minutes = int(
                math.ceil(duration_hours * 60)
            )

            elapsed_minutes = (
                current_minutes - start_minutes
            )

            # Do not schedule a destination if it exceeds
            # the remaining visiting hours.
            if (
                elapsed_minutes + duration_minutes
                > daily_limit_minutes
            ):

                # Try the next destination on another day.
                break

            start_display = format_time(current_minutes)

            end_minutes = current_minutes + duration_minutes

            end_display = format_time(end_minutes)

            itinerary_rows.append({
                "Day": day,
                "Destination_ID": destination["destination_id"],
                "State": destination["state"],
                "District": destination.get(
                    "district",
                    "Not available"
                ),
                "Category": destination.get(
                    "category",
                    "Not available"
                ),
                "Destination_Duration_Hours": round(
                    duration_hours, 2
                ),
                "Start_Time": start_display,
                "End_Time": end_display,
                "Suitability_Score": round(
                    float(
                        destination[
                            "predicted_suitability_score"
                        ]
                    ),
                    2
                ),
                "Average_Budget_INR": (
                    destination.get("average_budget_inr", np.nan)
                ),
            })

            current_minutes = end_minutes

            daily_destination_count += 1
            destination_index += 1

        # Continue to the next day even if this day has
        # fewer destinations than the configured maximum.

    itinerary = pd.DataFrame(itinerary_rows)

    if itinerary.empty:
        raise ValueError(
            "No destinations could be scheduled. "
            "Try increasing daily hours or changing the filters."
        )

    # -----------------------------------------------------
    # Save itinerary.
    # -----------------------------------------------------

    itinerary.to_csv(
        ITINERARY_PATH,
        index=False
    )

    # -----------------------------------------------------
    # Generate daily summary.
    # -----------------------------------------------------

    daily_summary = (
        itinerary.groupby("Day")
        .agg(
            State=("State", "first"),
            Total_Destinations=("Destination_ID", "count"),
            Total_Visiting_Hours=(
                "Destination_Duration_Hours",
                "sum"
            ),
            Average_Suitability_Score=(
                "Suitability_Score",
                "mean"
            ),
        )
        .reset_index()
    )

    daily_summary["Total_Visiting_Hours"] = (
        daily_summary["Total_Visiting_Hours"].round(2)
    )

    daily_summary["Average_Suitability_Score"] = (
        daily_summary["Average_Suitability_Score"].round(2)
    )

    daily_summary.to_csv(
        DAILY_SUMMARY_PATH,
        index=False
    )

    # -----------------------------------------------------
    # Display results.
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("GENERATED TRAVEL ITINERARY")
    print("=" * 60)

    print(f"Selected state: {selected_state}")
    print(f"Requested days: {num_days}")
    print(f"Destinations scheduled: {len(itinerary)}")

    print("\nDAY-WISE ITINERARY")
    print("-" * 60)

    print(itinerary.to_string(index=False))

    print("\nDAILY SUMMARY")
    print("-" * 60)

    print(daily_summary.to_string(index=False))

    print("\nFiles saved:")
    print(ITINERARY_PATH)
    print(DAILY_SUMMARY_PATH)

    return itinerary


# =========================================================
# 9. ALTERNATIVE FUNCTION NAME
# =========================================================

def generate_trip_itinerary(*args, **kwargs):
    """Compatibility alias for trip itinerary generation."""

    return generate_itinerary(*args, **kwargs)


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

if __name__ == "__main__":

    generate_itinerary(
        num_days=3,
        state=None,
        budget=None,
        daily_hours=8,
        max_destinations_per_day=3,
        start_time="09:00"
    )
