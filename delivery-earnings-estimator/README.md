# Delivery Partner Monthly Earnings Estimator

A supervised Machine Learning regression project that estimates the monthly earnings (in Indian Rupees, ₹) of a gig-work delivery partner based on their working conditions.

> **Disclaimer:** The dataset used in this project is **100% synthetic** and generated for educational purposes. The predictions are **educational estimates, not guaranteed earnings**.

---

## Project Overview & ML Pipeline

This project models monthly gig-work delivery partner earnings as a supervised regression problem:

1. **Synthetic Data Generation (`src/generate_data.py`)**:
   - Generates **500 synthetic delivery partner records** (`data/delivery_partners.csv`) with 5 input features and 1 target variable (`monthly_earnings` in ₹).
   - Earnings scale logically with daily working hours, monthly working days, average trip distance, rainy days (rain incentives), and city tier (`Tier 1 > Tier 2 > Tier 3`), with Gaussian noise for realistic variance.
2. **Preprocessing & Model Training (`src/train_model.py` & `notebooks/model_training.ipynb`)**:
   - Splits data into **80% training (400 records)** and **20% testing (100 records)** sets (`random_state=42`).
   - Uses a Scikit-learn `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")` for `city_tier`, `passthrough` for numeric features) inside a `Pipeline` with `LinearRegression()`.
   - Fits preprocessing **only on training data** to prevent data leakage.
   - **Test Evaluation:** Mean Absolute Error (**MAE**) = **₹865.33**, **R²** = **0.9331**.
   - Serializes the complete trained pipeline to `models/earnings_model.joblib` using `joblib`.
3. **Interactive Streamlit App (`app.py`)**:
   - Accepts user inputs with bounded sliders/selectors and clear units:
     - Daily working hours (`1.0–14.0 hours/day`)
     - Working days per month (`1–31 days/month`)
     - Average trip distance (`1.0–20.0 km/trip`)
     - Rainy days (`0–working_days days/month`)
     - City tier (`Tier 1`, `Tier 2`, `Tier 3`)
   - Computes **Prediction A** (entered hours) and **Prediction B** (`hours_per_day + 1.0`, keeping all other inputs identical), displays the difference in `₹`, plots a comparison bar chart (`st.bar_chart`), explains the estimate, and displays an educational disclaimer.

---

## Project Structure

```text
delivery-earnings-estimator/
├── data/
│   └── delivery_partners.csv     # Synthetic dataset (500 records)
├── models/
│   └── earnings_model.joblib     # Saved Scikit-learn ColumnTransformer + LinearRegression pipeline
├── notebooks/
│   └── model_training.ipynb      # EDA, visualizations, training, and evaluation notebook
├── screenshots/
│   ├── tier_1.png                # Streamlit demo screenshot (Tier 1)
│   ├── tier_2.png                # Streamlit demo screenshot (Tier 2)
│   └── tier_3.png                # Streamlit demo screenshot (Tier 3)
├── src/
│   ├── generate_data.py          # Synthetic dataset generator
│   └── train_model.py            # Model training, evaluation, and serialization script
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Features & Target

- `hours_per_day`: Daily working hours (`hours/day`)
- `working_days`: Working days per month (`days/month`)
- `avg_trip_distance`: Average trip distance (`km/trip`)
- `rainy_days`: Number of rainy working days per month (`days/month`)
- `city_tier`: City tier (`Tier 1`, `Tier 2`, `Tier 3`)
- `monthly_earnings` *(target)*: Estimated monthly earnings in INR (`₹`)

---

## Installation & How to Run

1. **Navigate to the project directory and activate a virtual environment:**

   ```bash
   cd delivery-earnings-estimator
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Generate the synthetic dataset:**

   ```bash
   python src/generate_data.py
   ```

4. **Train and save the model pipeline:**

   ```bash
   python src/train_model.py
   ```

5. *(Optional)* **Open or execute the Jupyter Notebook:**

   ```bash
   jupyter notebook notebooks/model_training.ipynb
   ```

6. **Launch the Streamlit web application:**

   ```bash
   streamlit run app.py
   ```

---

## Demo Screenshots

Screenshots captured across all three city tiers (default inputs: `8.0 hrs/day`, `25 days/month`, `5.0 km/trip`, `3 rainy days`):

- **Tier 1:** [screenshots/tier_1.png](screenshots/tier_1.png) — Prediction A: ₹29,672 | Prediction B: ₹31,106 (+₹1,434)
- **Tier 2:** [screenshots/tier_2.png](screenshots/tier_2.png) — Prediction A: ₹27,784 | Prediction B: ₹29,218 (+₹1,434)
- **Tier 3:** [screenshots/tier_3.png](screenshots/tier_3.png) — Prediction A: ₹26,305 | Prediction B: ₹27,739 (+₹1,434)
