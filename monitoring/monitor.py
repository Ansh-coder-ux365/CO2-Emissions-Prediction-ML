
import pandas as pd
import time
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
MONITOR_DIR = BASE_DIR / "monitoring"
LOG_FILE = MONITOR_DIR / "prediction_history.csv"

def record_prediction(country, year, prediction, response_time):
    record = {
        "timestamp": datetime.now().isoformat(),
        "country": country,
        "year": year,
        "prediction": prediction,
        "response_time_ms": response_time
    }

    df = pd.DataFrame([record])
    df.to_csv(
        LOG_FILE,
        mode="a",
        header=not LOG_FILE.exists(),
        index=False
    )

def get_monitoring_report():
    if not LOG_FILE.exists():
        return {"message": "No predictions recorded yet"}

    df = pd.read_csv(LOG_FILE)

    return {
        "total_predictions": len(df),
        "average_response_time_ms": round(
            df["response_time_ms"].mean(), 2
        ),
        "average_prediction": round(
            df["prediction"].mean(), 2
        )
    }

if __name__ == "__main__":
    start = time.perf_counter()

    sample_prediction = 1704958720.0
    response_time = (time.perf_counter() - start) * 1000

    record_prediction(
        "India", 2023, sample_prediction, response_time
    )

    print(get_monitoring_report())
