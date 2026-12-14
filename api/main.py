
import logging
import joblib
import pandas as pd
import time

from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from monitoring.monitor import record_prediction, get_monitoring_report

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
DATA_PATH = BASE_DIR / "data" / "processed_co2.csv"
LOG_DIR = BASE_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "api.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# Load model and dataset
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

countries = sorted(
    df.loc[
        df["Code"].fillna("").str.len() == 3,
        "Entity"
    ].dropna().unique().tolist()
)

country_lookup = {
    country.casefold(): country
    for country in countries
}

app = FastAPI(
    title="CO2 Emissions Prediction API",
    description="Predict annual CO2 emissions with monitoring",
    version="1.1.0"
)


@app.get("/")
def home():
    return {
        "message": "CO2 Prediction API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "XGBoost",
        "countries_available": len(countries)
    }


@app.get("/countries")
def get_countries():
    return {
        "count": len(countries),
        "countries": countries
    }


@app.get("/monitoring")
def monitoring():
    return get_monitoring_report()


# Keep this route before /predict/{country}
@app.get("/predict/all")
def predict_all(
    year: int = Query(2025, ge=1750, le=2025)
):
    start_time = time.perf_counter()

    input_data = pd.DataFrame({
        "Entity": countries,
        "Year": [year] * len(countries)
    })

    predictions = model.predict(input_data)

    response_time = (
        time.perf_counter() - start_time
    ) * 1000

    for country_name, value in zip(countries, predictions):
        record_prediction(
            country_name,
            year,
            max(0, float(value)),
            response_time
        )

    combined_prediction = max(
        0, float(predictions.sum())
    )

    logger.info(
        "Combined prediction for %s",
        year
    )

    return {
        "year": year,
        "countries_count": len(countries),
        "predicted_combined_emissions": round(
            combined_prediction, 2
        ),
        "unit": "tonnes"
    }


@app.get("/predict/{country}")
def predict_country(
    country: str,
    year: int = Query(2025, ge=1750, le=2025)
):
    start_time = time.perf_counter()

    matched = country_lookup.get(country.casefold())

    if matched is None:
        raise HTTPException(
            status_code=404,
            detail="Country not found"
        )

    input_data = pd.DataFrame([{
        "Entity": matched,
        "Year": year
    }])

    prediction = float(
        model.predict(input_data)[0]
    )

    prediction = max(0, prediction)

    response_time = (
        time.perf_counter() - start_time
    ) * 1000

    record_prediction(
        matched,
        year,
        prediction,
        response_time
    )

    logger.info(
        "Prediction for %s in %s",
        matched,
        year
    )

    return {
        "country": matched,
        "year": year,
        "predicted_annual_co2_emissions": round(
            prediction, 2
        ),
        "unit": "tonnes"
    }
