
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed_co2.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGET = "Annual CO₂ emissions"


def load_data():
    df = pd.read_csv(DATA_PATH)

    # Keep individual countries, not regional aggregates
    df = df[df["Code"].fillna("").str.len() == 3].copy()

    df = df[df["Year"] <= 2023]
    df = df.dropna(subset=["Entity", "Year", TARGET])

    df["Year"] = pd.to_numeric(df["Year"])
    df[TARGET] = pd.to_numeric(df[TARGET])

    return df


def main():
    df = load_data()

    # Time-based split: train on earlier years,
    # evaluate on later years
    train = df[df["Year"] <= 2015]
    test = df[
        (df["Year"] >= 2016) &
        (df["Year"] <= 2023)
    ]

    X_train = train[["Entity", "Year"]]
    y_train = train[TARGET]

    X_test = test[["Entity", "Year"]]
    y_test = test[TARGET]

    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    if train.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    # Preprocessing
    preprocessing = ColumnTransformer([
        (
            "country",
            OneHotEncoder(handle_unknown="ignore"),
            ["Entity"]
        ),
        (
            "year",
            "passthrough",
            ["Year"]
        )
    ])

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    }

    # Baseline: predict the training-set mean
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    results = [{
        "Model": "Baseline",
        "MAE": mean_absolute_error(y_test, baseline_predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, baseline_predictions)),
        "R2": r2_score(y_test, baseline_predictions)
    }]

    best_model = None
    best_rmse = float("inf")
    best_name = None

    # Train and compare ML models
    for name, estimator in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_name = name

  
    # Save comparison
    results_df = pd.DataFrame(results)
    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Retrain selected model on all available data
    best_model.fit(
        df[["Entity", "Year"]],
        df[TARGET]
    )

    # Save final deployment model
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib"
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))
    print("\nBest ML model:", best_name)
    print("Best RMSE:", best_rmse)
    print("Model saved successfully!")


if __name__ == "__main__":
    main()
