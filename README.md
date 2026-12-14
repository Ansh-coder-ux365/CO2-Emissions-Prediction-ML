# CO2 Emissions Prediction using Machine Learning

An end-to-end Machine Learning project that predicts annual CO₂ emissions for countries using historical emissions data. The project includes data ingestion, exploratory data analysis, model comparison, a trained prediction model, a FastAPI REST API, monitoring, automated tests, and Docker deployment.

## Project Overview

This project uses historical CO₂ emissions data to train and evaluate multiple Machine Learning models. The best-performing model is used to provide country-level annual emissions predictions through a REST API.

## Technologies Used

- Python 3.13
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- FastAPI
- Uvicorn
- Pytest
- Docker

## Model Performance

Four models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² score.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Baseline | 180,407,429.05 | 846,229,808.74 | -0.0125 |
| Linear Regression | 167,160,494.02 | 677,330,848.14 | 0.3513 |
| Random Forest | 62,071,389.93 | 142,972,561.27 | 0.9711 |
| XGBoost | 47,421,070.89 | 130,677,389.25 | **0.9759** |

**Best Model: XGBoost**

XGBoost achieved an R² score of approximately 97.59% and the lowest MAE among the evaluated models.

## Project Structure

```text
CO2-Emissions-Prediction-ML/
│
├── api/
│   └── main.py
│
├── data/
│   ├── owid-co2-data.csv
│   └── processed_co2.csv
│
├── models/
│   └── best_model.joblib
│
├── monitoring/
│   ├── monitor.py
│   └── prediction_history.csv
│
├── reports/
│   ├── model_comparison.csv
│   └── figures/
│
├── src/
│   ├── data_ingestion.py
│   ├── eda.py
│   ├── main.py
│   ├── run_tests.py
│   └── train.py
│
├── tests/
│   ├── test_api.py
│   ├── test_logging.py
│   └── test_model.py
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── run_tests.py
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Ansh-coder-ux365/CO2-Emissions-Prediction-ML.git
cd CO2-Emissions-Prediction-ML
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the API

Start the FastAPI server:

```bash
python -m uvicorn api.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Endpoint | Description |
|---|---|
| `/predict/{country}?year=2023` | Predict annual CO₂ emissions for a country |
| `/predict/all?year=2023` | Get combined predictions for all supported countries |
| `/monitoring` | View prediction monitoring statistics |
| `/docs` | Interactive API documentation |

### Example Prediction

Request:

```text
GET /predict/India?year=2023
```

Example response:

```json
{
  "country": "India",
  "year": 2023,
  "predicted_annual_co2_emissions": 1704958720.0,
  "unit": "tonnes"
}
```

## Monitoring

The monitoring module records prediction activity, including:

- Country
- Prediction year
- Predicted emissions
- Timestamp
- API response time

The `/monitoring` endpoint provides prediction statistics, including total predictions, average response time, and average prediction.

## Run Tests

Execute the complete test suite:

```bash
python run_tests.py
```

The project has successfully passed all 9 automated tests.

## Docker Deployment

Build the Docker image:

```bash
docker build -t co2-emissions-api .
```

Run the container:

```bash
docker run -d --name co2-container -p 8000:8000 co2-emissions-api
```

Check the running container:

```bash
docker ps
```

Open:

http://127.0.0.1:8000/docs

## Exploratory Data Analysis

The project includes visualizations for:

- Global CO₂ emissions trends
- Distribution of emissions
- Top 10 emitting countries

These visualizations are available in `reports/figures/`.

## Data Source

Historical CO₂ emissions dataset from Our World in Data:

https://github.com/owid/co2-data

## Author

**Ansh Kumar Sharma**

GitHub: https://github.com/Ansh-coder-ux365

## Disclaimer

This project is developed for educational and machine learning demonstration purposes. Predictions are model estimates and should not be treated as official emissions statistics.
