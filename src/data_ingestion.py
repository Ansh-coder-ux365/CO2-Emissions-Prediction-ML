
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "owid-co2-data.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed_co2.csv"


def load_data():
    """Load the original CO2 dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    return df


def clean_data(df):
    """Clean and prepare the dataset."""
    emissions_col = next(
        (col for col in df.columns if "emissions" in col.lower()),
        None
    )

    if emissions_col is None:
        raise ValueError("No emissions column found in dataset.")

    required = ["Entity", "Year", emissions_col]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df = df.dropna(subset=required).copy()
    df = df.drop_duplicates(subset=["Entity", "Year"])

    return df


def main():
    df = load_data()
    df = clean_data(df)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nData cleaning completed!")
    print("Cleaned shape:", df.shape)
    print("Countries/entities:", df["Entity"].nunique())
    print("Year range:", df["Year"].min(), "-", df["Year"].max())
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
