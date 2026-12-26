"""
Synthetic Dataset Generator for Delivery Partner Monthly Earnings Estimator.

NOTE:
This script generates a purely SYNTHETIC dataset for educational and
demonstration purposes. The numbers do not represent actual earnings from any
specific delivery platform and should not be treated as guaranteed income.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_dataset(
    n_samples: int = 500, random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate a synthetic dataset of gig-work delivery partners.

    Parameters
    ----------
    n_samples : int
        Number of synthetic delivery partner records to generate (default: 500).
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with features and target variable `monthly_earnings` (in INR).
    """
    rng = np.random.default_rng(random_seed)

    # 1. Daily working hours (typically between 3.0 and 12.0 hours/day)
    hours_per_day = np.round(
        np.clip(rng.normal(loc=7.5, scale=2.0, size=n_samples), 3.0, 12.0), 1
    )

    # 2. Working days per month (between 15 and 30 days)
    working_days = rng.integers(low=15, high=31, size=n_samples)

    # 3. Average trip distance in km (typically between 2.0 and 12.0 km)
    avg_trip_distance = np.round(
        np.clip(rng.normal(loc=5.2, scale=1.8, size=n_samples), 2.0, 12.0), 1
    )

    # 4. Rainy days per month (cannot exceed working_days; typically 0 to 12)
    max_rainy = np.minimum(12, working_days)
    rainy_days = np.array(
        [rng.integers(low=0, high=m + 1) for m in max_rainy]
    )

    # 5. City tier (Tier 1 = metro, Tier 2 = mid-size, Tier 3 = smaller city)
    city_tiers = np.array(["Tier 1", "Tier 2", "Tier 3"])
    city_tier = rng.choice(city_tiers, size=n_samples, p=[0.45, 0.35, 0.20])

    # City tier base allowance / demand premium in Indian Rupees (INR)
    tier_bonus_map = {
        "Tier 1": 3500.0,
        "Tier 2": 1600.0,
        "Tier 3": 0.0,
    }
    city_tier_bonus = np.array([tier_bonus_map[tier] for tier in city_tier])

    # 6. Monthly earnings (target variable in INR)
    # Realistic additive relationships + random noise so Linear Regression
    # captures the core drivers while retaining natural variance.
    base_earnings = 1000.0
    noise = rng.normal(loc=0.0, scale=950.0, size=n_samples)

    monthly_earnings = (
        base_earnings
        + (hours_per_day * 1450.0)      # More daily hours -> higher earnings
        + (working_days * 480.0)        # More working days -> higher earnings
        + (avg_trip_distance * 250.0)   # Longer trips -> higher distance pay
        + (rainy_days * 140.0)          # Rain surge / incentive per rainy day
        + city_tier_bonus               # Higher demand & base rates in larger cities
        + noise
    )

    # Ensure earnings stay positive and realistic (minimum ₹4,500)
    monthly_earnings = np.round(np.clip(monthly_earnings, 4500.0, None), 2)

    df = pd.DataFrame(
        {
            "hours_per_day": hours_per_day,
            "working_days": working_days,
            "avg_trip_distance": avg_trip_distance,
            "rainy_days": rainy_days,
            "city_tier": city_tier,
            "monthly_earnings": monthly_earnings,
        }
    )

    return df


def main() -> None:
    """Generate the synthetic dataset and save it to data/delivery_partners.csv."""
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "delivery_partners.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_dataset(n_samples=500, random_seed=42)
    df.to_csv(output_path, index=False)

    print("=" * 60)
    print("Synthetic Dataset Generated Successfully")
    print("Note: Data is synthetic and for educational purposes only.")
    print("=" * 60)
    print(f"Saved to: {output_path}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    print("Summary Statistics (Numeric Columns):")
    print(df.describe().round(2))
    print("\nCity Tier Distribution:")
    print(df["city_tier"].value_counts())


if __name__ == "__main__":
    main()
