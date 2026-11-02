
from pathlib import Path
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ITINERARY_PATH = DATA_DIR / "generated_itinerary.csv"

RECOMMENDATIONS_PATH = (
    DATA_DIR / "validated_recommendations.csv"
)

OUTPUT_DIR = DATA_DIR / "expense_reports"

BREAKDOWN_PATH = OUTPUT_DIR / "expense_breakdown.csv"
SUMMARY_PATH = OUTPUT_DIR / "expense_summary.csv"
DETAILS_PATH = OUTPUT_DIR / "expense_estimation_details.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. DEFAULT EXPENSE SETTINGS
# =========================================================

DEFAULT_TRAVELERS = 2

DEFAULT_FOOD_PER_PERSON_PER_DAY = 500

DEFAULT_MISC_PER_PERSON_PER_DAY = 300

DEFAULT_CONTINGENCY_PERCENT = 10

DEFAULT_PERSONS_PER_ROOM = 2


# =========================================================
# 3. LOAD DATASETS
# =========================================================

def load_datasets():

    if not ITINERARY_PATH.exists():
        raise FileNotFoundError(
            f"Itinerary file not found:\n{ITINERARY_PATH}\n"
            "Run itinerary_engine.py first."
        )

    if not RECOMMENDATIONS_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation file not found:\n"
            f"{RECOMMENDATIONS_PATH}"
        )

    itinerary = pd.read_csv(ITINERARY_PATH)

    recommendations = pd.read_csv(
        RECOMMENDATIONS_PATH
    )

    if itinerary.empty:
        raise ValueError("The generated itinerary is empty.")

    if "Destination_ID" not in itinerary.columns:
        raise ValueError(
            "Destination_ID column is missing from itinerary."
        )

    if "destination_id" not in recommendations.columns:
        raise ValueError(
            "destination_id column is missing from recommendations."
        )

    print("Datasets loaded successfully.")
    print(f"Itinerary destinations: {len(itinerary)}")
    print(f"Recommendation records: {len(recommendations)}")

    return itinerary, recommendations


# =========================================================
# 4. DATA PREPARATION
# =========================================================

def prepare_expense_data(itinerary, recommendations):

    itinerary = itinerary.copy()
    recommendations = recommendations.copy()

    itinerary["Destination_ID"] = (
        itinerary["Destination_ID"].astype(str).str.strip()
    )

    recommendations["destination_id"] = (
        recommendations["destination_id"].astype(str).str.strip()
    )

    numeric_columns = [
        "price_per_night_inr",
        "cost_inr",
        "entry_fee_inr",
    ]

    for column in numeric_columns:

        if column in recommendations.columns:

            recommendations[column] = pd.to_numeric(
                recommendations[column],
                errors="coerce"
            )

            recommendations.loc[
                recommendations[column] < 0,
                column
            ] = np.nan

    # One destination can have multiple monthly weather rows.
    # Keep one row per destination for expense calculations.
    recommendations = recommendations.drop_duplicates(
        subset=["destination_id"],
        keep="first"
    )

    expense_columns = [
        "destination_id",
        "price_per_night_inr",
        "cost_inr",
        "entry_fee_inr",
    ]

    available_columns = [
        column
        for column in expense_columns
        if column in recommendations.columns
    ]

    expense_data = recommendations[available_columns].copy()

    merged = itinerary.merge(
        expense_data,
        left_on="Destination_ID",
        right_on="destination_id",
        how="left"
    )

    return merged


# =========================================================
# 5. VALIDATE USER INPUTS
# =========================================================

def validate_inputs(
    travelers,
    food_per_person_per_day,
    misc_per_person_per_day,
    contingency_percent,
    persons_per_room,
    budget,
):

    if travelers <= 0:
        raise ValueError("Number of travelers must be positive.")

    if food_per_person_per_day < 0:
        raise ValueError("Food expense cannot be negative.")

    if misc_per_person_per_day < 0:
        raise ValueError("Miscellaneous expense cannot be negative.")

    if contingency_percent < 0:
        raise ValueError("Contingency percentage cannot be negative.")

    if persons_per_room <= 0:
        raise ValueError("Persons per room must be positive.")

    if budget is not None and budget < 0:
        raise ValueError("Budget cannot be negative.")


# =========================================================
# 6. CALCULATE TRIP DURATION
# =========================================================

def calculate_trip_days(itinerary):

    if "Day" in itinerary.columns:

        day_values = pd.to_numeric(
            itinerary["Day"],
            errors="coerce"
        ).dropna()

        if not day_values.empty:
            return int(day_values.nunique())

    return max(len(itinerary), 1)


# =========================================================
# 7. HOTEL EXPENSE ESTIMATION
# =========================================================

def estimate_hotel_expense(
    merged_data,
    recommendations,
    travelers,
    nights,
    persons_per_room,
):

    rooms_required = math.ceil(
        travelers / persons_per_room
    )

    if nights == 0:

        return {
            "amount": 0.0,
            "rooms_required": rooms_required,
            "nightly_rate": 0.0,
            "rate_source": "No overnight stay",
            "missing_rates": 0,
        }

    if "price_per_night_inr" not in merged_data.columns:
        raise ValueError(
            "price_per_night_inr is missing from the dataset."
        )

    rates = pd.to_numeric(
        merged_data["price_per_night_inr"],
        errors="coerce"
    )

    rates = rates[
        rates.notna() & (rates > 0)
    ]

    if not rates.empty:

        nightly_rate = float(rates.median())
        rate_source = "Median rate of selected destinations"

    else:

        if "price_per_night_inr" not in recommendations.columns:
            raise ValueError(
                "No hotel price information is available."
            )

        all_rates = pd.to_numeric(
            recommendations["price_per_night_inr"],
            errors="coerce"
        )

        all_rates = all_rates[
            all_rates.notna() & (all_rates > 0)
        ]

        if all_rates.empty:
            raise ValueError(
                "No valid hotel nightly rates are available."
            )

        nightly_rate = float(all_rates.median())
        rate_source = "Median rate of full recommendation dataset"

    missing_rates = int(
        merged_data["price_per_night_inr"].isna().sum()
    )

    total_hotel_cost = (
        nightly_rate * rooms_required * nights
    )

    return {
        "amount": total_hotel_cost,
        "rooms_required": rooms_required,
        "nightly_rate": nightly_rate,
        "rate_source": rate_source,
        "missing_rates": missing_rates,
    }


# =========================================================
# 8. TRANSPORT EXPENSE ESTIMATION
# =========================================================

def estimate_transport_expense(merged_data, recommendations):

    if "cost_inr" not in merged_data.columns:

        return {
            "amount": 0.0,
            "missing_destinations": len(merged_data),
            "imputed_destinations": 0,
            "status": "Transport cost column unavailable",
        }

    costs = pd.to_numeric(
        merged_data["cost_inr"],
        errors="coerce"
    )

    costs = costs.where(costs >= 0)

    missing_count = int(costs.isna().sum())

    available_costs = costs.dropna()

    if not available_costs.empty:

        median_transport_cost = float(
            available_costs.median()
        )

        # Fill missing destination estimates transparently.
        costs = costs.fillna(median_transport_cost)

        total_transport_cost = float(costs.sum())

        status = (
            "Missing destination costs estimated using "
            "the itinerary median"
        )

        imputed_count = missing_count

    else:

        total_transport_cost = 0.0
        imputed_count = 0

        status = (
            "No transport estimates available; "
            "transport total is incomplete"
        )

    return {
        "amount": total_transport_cost,
        "missing_destinations": missing_count,
        "imputed_destinations": imputed_count,
        "status": status,
    }


# =========================================================
# 9. ENTRY FEE ESTIMATION
# =========================================================

def estimate_entry_fee(merged_data, travelers):

    if "entry_fee_inr" not in merged_data.columns:

        return {
            "amount": 0.0,
            "missing_destinations": len(merged_data),
            "status": "Entry fee information unavailable",
        }

    fees = pd.to_numeric(
        merged_data["entry_fee_inr"],
        errors="coerce"
    )

    fees = fees.where(fees >= 0)

    missing_count = int(fees.isna().sum())

    # Missing entry fees are excluded, not assumed to be free.
    known_fee_total = float(fees.sum())

    total_entry_fee = known_fee_total * travelers

    if missing_count > 0:

        status = (
            "Only known entry fees included; "
            "some destination fees are missing"
        )

    else:

        status = "All destination entry fees available"

    return {
        "amount": total_entry_fee,
        "missing_destinations": missing_count,
        "status": status,
    }


# =========================================================
# 10. FOOD AND MISCELLANEOUS EXPENSES
# =========================================================

def estimate_food_expense(
    travelers,
    trip_days,
    food_per_person_per_day,
):

    return (
        travelers
        * trip_days
        * food_per_person_per_day
    )


def estimate_misc_expense(
    travelers,
    trip_days,
    misc_per_person_per_day,
):

    return (
        travelers
        * trip_days
        * misc_per_person_per_day
    )


# =========================================================
# 11. BUILD EXPENSE BREAKDOWN
# =========================================================

def build_expense_breakdown(
    hotel,
    transport,
    entry_fee,
    food,
    miscellaneous,
    contingency,
):

    breakdown = pd.DataFrame([
        {
            "Expense_Category": "Hotel",
            "Estimated_Amount_INR": hotel["amount"],
            "Calculation_Basis": (
                f"{hotel['rooms_required']} rooms x "
                f"{hotel['nightly_rate']:.2f} INR x "
                "number of nights"
            ),
            "Data_Status": hotel["rate_source"],
        },
        {
            "Expense_Category": "Transport",
            "Estimated_Amount_INR": transport["amount"],
            "Calculation_Basis": (
                "Sum of available destination transport estimates"
            ),
            "Data_Status": transport["status"],
        },
        {
            "Expense_Category": "Entry Fees",
            "Estimated_Amount_INR": entry_fee["amount"],
            "Calculation_Basis": (
                "Known entry fees x number of travelers"
            ),
            "Data_Status": entry_fee["status"],
        },
        {
            "Expense_Category": "Food",
            "Estimated_Amount_INR": food,
            "Calculation_Basis": (
                "Travelers x days x food cost per person per day"
            ),
            "Data_Status": "Based on user-provided estimate",
        },
        {
            "Expense_Category": "Miscellaneous",
            "Estimated_Amount_INR": miscellaneous,
            "Calculation_Basis": (
                "Travelers x days x miscellaneous cost per person per day"
            ),
            "Data_Status": "Based on user-provided estimate",
        },
        {
            "Expense_Category": "Contingency",
            "Estimated_Amount_INR": contingency,
            "Calculation_Basis": "Configured percentage of base expenses",
            "Data_Status": "Calculated estimate",
        },
    ])

    breakdown["Estimated_Amount_INR"] = (
        breakdown["Estimated_Amount_INR"].round(2)
    )

    return breakdown


# =========================================================
# 12. GENERATE FINAL EXPENSE SUMMARY
# =========================================================

def generate_expense_summary(
    breakdown,
    travelers,
    trip_days,
    nights,
    budget,
    transport,
    entry_fee,
):

    base_total = float(
        breakdown.loc[
            breakdown["Expense_Category"] != "Contingency",
            "Estimated_Amount_INR"
        ].sum()
    )

    contingency_amount = float(
        breakdown.loc[
            breakdown["Expense_Category"] == "Contingency",
            "Estimated_Amount_INR"
        ].sum()
    )

    grand_total = base_total + contingency_amount

    per_person_cost = (
        grand_total / travelers
    )

    if budget is not None:

        budget_remaining = budget - grand_total

        if grand_total <= budget:
            budget_status = "Within budget"
        else:
            budget_status = "Over budget"

    else:

        budget_remaining = np.nan
        budget_status = "Budget not provided"

    summary = pd.DataFrame([{
        "Travelers": travelers,
        "Trip_Days": trip_days,
        "Nights": nights,
        "Base_Expense_INR": round(base_total, 2),
        "Contingency_INR": round(contingency_amount, 2),
        "Total_Estimated_Expense_INR": round(grand_total, 2),
        "Estimated_Cost_Per_Person_INR": round(
            per_person_cost, 2
        ),
        "Budget_INR": budget,
        "Budget_Remaining_INR": (
            round(budget_remaining, 2)
            if not pd.isna(budget_remaining)
            else np.nan
        ),
        "Budget_Status": budget_status,
        "Missing_Transport_Destinations": (
            transport["missing_destinations"]
        ),
        "Missing_Entry_Fee_Destinations": (
            entry_fee["missing_destinations"]
        ),
    }])

    return summary


# =========================================================
# 13. MAIN EXPENSE ESTIMATION FUNCTION
# =========================================================

def estimate_expenses(
    travelers=DEFAULT_TRAVELERS,
    nights=None,
    food_per_person_per_day=DEFAULT_FOOD_PER_PERSON_PER_DAY,
    misc_per_person_per_day=DEFAULT_MISC_PER_PERSON_PER_DAY,
    contingency_percent=DEFAULT_CONTINGENCY_PERCENT,
    budget=None,
    persons_per_room=DEFAULT_PERSONS_PER_ROOM,
):

    validate_inputs(
        travelers,
        food_per_person_per_day,
        misc_per_person_per_day,
        contingency_percent,
        persons_per_room,
        budget,
    )

    print("=" * 65)
    print("TRUSTWORTHY AI TRAVEL PLANNER")
    print("TRIP EXPENSE ESTIMATION")
    print("=" * 65)

    itinerary, recommendations = load_datasets()

    trip_days = calculate_trip_days(itinerary)

    if nights is None:
        nights = max(trip_days - 1, 0)

    if nights < 0:
        raise ValueError("Number of nights cannot be negative.")

    merged_data = prepare_expense_data(
        itinerary,
        recommendations
    )

    print("\nTRIP INFORMATION")
    print("-" * 65)
    print(f"Travelers: {travelers}")
    print(f"Trip days: {trip_days}")
    print(f"Overnight stays: {nights}")
    print(f"Destinations: {len(merged_data)}")

    # Hotel
    hotel = estimate_hotel_expense(
        merged_data,
        recommendations,
        travelers,
        nights,
        persons_per_room,
    )

    # Transport
    transport = estimate_transport_expense(
        merged_data,
        recommendations
    )

    # Entry fees
    entry_fee = estimate_entry_fee(
        merged_data,
        travelers
    )

    # Food
    food = estimate_food_expense(
        travelers,
        trip_days,
        food_per_person_per_day
    )

    # Miscellaneous
    miscellaneous = estimate_misc_expense(
        travelers,
        trip_days,
        misc_per_person_per_day
    )

    # Base expenses
    base_total = (
        hotel["amount"]
        + transport["amount"]
        + entry_fee["amount"]
        + food
        + miscellaneous
    )

    # Contingency
    contingency = (
        base_total * contingency_percent / 100
    )

    breakdown = build_expense_breakdown(
        hotel,
        transport,
        entry_fee,
        food,
        miscellaneous,
        contingency,
    )

    summary = generate_expense_summary(
        breakdown,
        travelers,
        trip_days,
        nights,
        budget,
        transport,
        entry_fee,
    )

    # Save outputs
    breakdown.to_csv(
        BREAKDOWN_PATH,
        index=False
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    # Save calculation details and limitations.
    details = {
        "project": "Trustworthy AI Travel Planner",
        "generated_at": datetime.now().isoformat(),
        "inputs": {
            "travelers": travelers,
            "trip_days": trip_days,
            "nights": nights,
            "food_per_person_per_day": food_per_person_per_day,
            "misc_per_person_per_day": misc_per_person_per_day,
            "contingency_percent": contingency_percent,
            "persons_per_room": persons_per_room,
            "budget": budget,
        },
        "hotel": hotel,
        "transport": transport,
        "entry_fees": entry_fee,
        "limitations": [
            "Hotel expense uses a median estimated nightly room rate.",
            "Room sharing is based on the configured persons per room.",
            "Transport cost is based on dataset destination estimates, "
            "not a verified route fare.",
            "Transport estimates may not represent the complete journey "
            "and may overlap between destinations.",
            "Missing transport values are imputed using the itinerary "
            "median when available.",
            "Missing entry fees are excluded and are not treated as free.",
            "Food and miscellaneous costs are user-provided estimates.",
            "Contingency is calculated as a percentage of base expenses.",
            "No live hotel, transport, or attraction prices are retrieved."
        ],
    }

    with open(
        DETAILS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(details, file, indent=4)

    # Display results
    print("\nEXPENSE BREAKDOWN")
    print("-" * 65)
    print(breakdown.to_string(index=False))

    print("\nFINAL EXPENSE SUMMARY")
    print("-" * 65)
    print(summary.to_string(index=False))

    print("\nOUTPUT FILES")
    print("-" * 65)
    print(BREAKDOWN_PATH)
    print(SUMMARY_PATH)
    print(DETAILS_PATH)

    print("\nEXPENSE ESTIMATION COMPLETED")
    print("=" * 65)

    return breakdown, summary


# =========================================================
# 14. COMPATIBILITY FUNCTION
# =========================================================

def estimate_trip_expenses(*args, **kwargs):
    """Alternative function name for expense estimation."""

    return estimate_expenses(*args, **kwargs)


# =========================================================
# 15. MAIN EXECUTION
# =========================================================

if __name__ == "__main__":

    estimate_expenses(
        travelers=2,
        nights=None,
        food_per_person_per_day=500,
        misc_per_person_per_day=300,
        contingency_percent=10,
        budget=None,
        persons_per_room=2,
    )
