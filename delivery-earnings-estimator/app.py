"""
Streamlit Web Application: Delivery Partner Monthly Earnings Estimator

Loads the pre-trained Scikit-learn pipeline (preprocessing + Linear Regression)
and estimates monthly earnings in Indian Rupees (₹) for:
  - Prediction A: Entered daily working hours
  - Prediction B: Entered daily working hours + 1 additional hour per day

Disclaimer:
This application uses a model trained on synthetic data for educational
purposes only. Predictions are estimates, not guaranteed earnings.
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "models" / "earnings_model.joblib"


@st.cache_resource
def load_model(model_path: Path):
    """Load and cache the trained Scikit-learn pipeline."""
    return joblib.load(model_path)


def format_inr(amount: float) -> str:
    """Format a numeric amount in Indian Rupees (₹)."""
    return f"₹{amount:,.0f}"


def main() -> None:
    st.set_page_config(
        page_title="Delivery Partner Monthly Earnings Estimator",
        page_icon="🛵",
        layout="centered",
    )

    st.title("🛵 Delivery Partner Monthly Earnings Estimator")
    st.markdown(
        "Estimate monthly gig-work delivery earnings based on daily working "
        "hours, monthly working days, trip distance, rainy days, and city tier."
    )

    # Disclaimer banner
    st.info(
        "**Educational Disclaimer:** This model is trained on a **synthetic "
        "dataset** created for a college Machine Learning project. The values "
        "shown are **educational estimates, not guaranteed earnings**."
    )

    if not MODEL_PATH.exists():
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. "
            "Please run `python src/generate_data.py` and "
            "`python src/train_model.py` first."
        )
        return

    pipeline = load_model(MODEL_PATH)

    st.subheader("Working Conditions")

    col1, col2 = st.columns(2)

    with col1:
        hours_per_day = st.slider(
            label="Daily working hours (hours/day)",
            min_value=1.0,
            max_value=14.0,
            value=8.0,
            step=0.5,
            help="Average number of hours worked per day.",
        )

        avg_trip_distance = st.slider(
            label="Average trip distance (km/trip)",
            min_value=1.0,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="Average delivery distance per order in kilometers.",
        )

        city_tier = st.selectbox(
            label="City tier",
            options=["Tier 1", "Tier 2", "Tier 3"],
            index=0,
            help="Tier 1: Metro cities, Tier 2: Mid-size cities, Tier 3: Smaller cities.",
        )

    with col2:
        working_days = st.slider(
            label="Working days per month (days/month)",
            min_value=1,
            max_value=31,
            value=25,
            step=1,
            help="Total days worked in a month.",
        )

        rainy_days = st.slider(
            label="Number of rainy days (days/month)",
            min_value=0,
            max_value=working_days,
            value=min(3, working_days),
            step=1,
            help="Number of working days with rain (cannot exceed working days).",
        )

    # Prepare input DataFrames for Prediction A (current hours) and
    # Prediction B (+1 additional hour/day, keeping all other inputs identical)
    input_a = pd.DataFrame(
        [
            {
                "hours_per_day": float(hours_per_day),
                "working_days": int(working_days),
                "avg_trip_distance": float(avg_trip_distance),
                "rainy_days": int(rainy_days),
                "city_tier": city_tier,
            }
        ]
    )

    input_b = input_a.copy()
    input_b["hours_per_day"] = float(hours_per_day) + 1.0

    # Generate predictions
    prediction_a = float(pipeline.predict(input_a)[0])
    prediction_b = float(pipeline.predict(input_b)[0])
    difference = prediction_b - prediction_a

    st.divider()
    st.subheader("Estimated Monthly Earnings")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric(
            label=f"Prediction A ({hours_per_day:.1f} hrs/day)",
            value=format_inr(prediction_a),
        )

    with metric_col2:
        st.metric(
            label=f"Prediction B ({hours_per_day + 1.0:.1f} hrs/day)",
            value=format_inr(prediction_b),
            delta=f"+{format_inr(difference)}",
        )

    with metric_col3:
        st.metric(
            label="Extra Hour Impact (+1 hr/day)",
            value=format_inr(difference),
        )

    # Bar chart comparing Prediction A and Prediction B
    st.subheader("Earnings Comparison")
    chart_df = pd.DataFrame(
        {
            "Scenario": [
                f"Prediction A ({hours_per_day:.1f} hrs/day)",
                f"Prediction B ({hours_per_day + 1.0:.1f} hrs/day)",
            ],
            "Estimated Monthly Earnings (₹)": [prediction_a, prediction_b],
        }
    ).set_index("Scenario")

    st.bar_chart(chart_df)

    # Brief explanation of the prediction
    st.subheader("How to Interpret This Estimate")
    st.markdown(
        f"""
        - **Prediction A ({format_inr(prediction_a)})** estimates your monthly
          earnings for **{hours_per_day:.1f} hours/day** over **{working_days}
          working days** in a **{city_tier}** city with an average trip distance
          of **{avg_trip_distance:.1f} km** and **{rainy_days} rainy days**.
        - **Prediction B ({format_inr(prediction_b)})** keeps all other factors
          unchanged and adds **1 extra working hour per day**
          (**{hours_per_day + 1.0:.1f} hours/day**), resulting in an estimated
          difference of **{format_inr(difference)}** per month.
        - **Drivers of earnings:** Higher daily hours, more working days per
          month, longer average trip distances, rain-day incentives, and higher
          city-tier demand all contribute positively to estimated earnings.
        """
    )

    st.caption(
        "Disclaimer: Built with a Linear Regression model trained on synthetic "
        "data. Estimates are for educational demonstration only and do not "
        "guarantee actual platform payouts."
    )


if __name__ == "__main__":
    main()
