
import logging
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException, Query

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

# Load trained model and country data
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
    description="Predict annual CO2 emissions for individual countries and all countries combined.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "CO2 Emissions Prediction API is running!",
        "docs": "/docs"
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


@app.get("/predict/{country}")
def predict_country(
    country: str,
    year: int = Query(2025, ge=1750, le=2025)
):
    matched_country = country_lookup.get(country.casefold())

    if matched_country is None:
        raise HTTPException(
            status_code=404,
            detail="Country not found. Check /countries."
        )

    input_data = pd.DataFrame([{
        "Entity": matched_country,
        "Year": year
    }])

    prediction = float(model.predict(input_data)[0])

    logger.info(
        "Prediction generated for %s, year %s",
        matched_country,
        year
    )

    return {
        "country": matched_country,
        "year": year,
        "predicted_annual_co2_emissions": round(
            max(0, prediction), 2
        ),
        "unit": "tonnes"
    }


@app.get("/predict/all")
def predict_all(
    year: int = Query(2025, ge=1750, le=2025)
):
    input_data = pd.DataFrame({
        "Entity": countries,
        "Year": [year] * len(countries)
    })

    predictions = model.predict(input_data)

    total = float(predictions.sum())

    logger.info(
        "Combined prediction generated for year %s",
        year
    )

    return {
        "year": year,
        "countries_count": len(countries),
        "predicted_combined_emissions": round(
            max(0, total), 2
        ),
        "unit": "tonnes"
    }
