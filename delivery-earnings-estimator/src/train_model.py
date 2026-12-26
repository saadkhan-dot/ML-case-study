"""
Model Training Script for Delivery Partner Monthly Earnings Estimator.

Loads the synthetic dataset, explores basic statistics, builds a Scikit-learn
ColumnTransformer + Pipeline (to prevent data leakage), trains a Linear
Regression model, evaluates test Mean Absolute Error (MAE), and saves the
complete pipeline using Joblib.
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "hours_per_day",
    "working_days",
    "avg_trip_distance",
    "rainy_days",
]
CATEGORICAL_FEATURES = ["city_tier"]
TARGET_COLUMN = "monthly_earnings"


def build_pipeline() -> Pipeline:
    """
    Create a Scikit-learn Pipeline combining preprocessing and Linear Regression.

    Using a Pipeline ensures that OneHotEncoder is fitted ONLY on training data
    during `pipeline.fit(X_train, y_train)`, preventing data leakage.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    return model_pipeline


def main() -> None:
    """Load data, train pipeline, evaluate MAE, and serialize the model."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "delivery_partners.csv"
    model_path = project_root / "models" / "earnings_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    df = pd.read_csv(data_path)
    print(f"Loaded dataset from: {data_path}")
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Missing values:\n{df.isnull().sum()}\n")

    # 2. Separate input features (X) and target variable (y)
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    # 3. Split into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set size: {len(X_train)} records")
    print(f"Testing set size:  {len(X_test)} records\n")

    # 4. Build and fit the preprocessing + model pipeline on training data ONLY
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # 5. Evaluate on the held-out test set
    y_pred = pipeline.predict(X_test)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    print("=" * 60)
    print("Model Evaluation Results (Test Set)")
    print("=" * 60)
    print(f"Test MAE: ₹{test_mae:,.2f}")
    print(f"Test R²:  {test_r2:.4f}")
    print("=" * 60)

    # 6. Save the complete trained pipeline (preprocessor + model)
    joblib.dump(pipeline, model_path)
    print(f"\nSaved complete trained pipeline to: {model_path}")


if __name__ == "__main__":
    main()
