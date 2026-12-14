
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed_co2.csv"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# 1. Global emissions trend
world = df[df["Entity"] == "World"].copy()

if not world.empty:
    plt.figure(figsize=(12, 6))
    sns.lineplot(
        data=world,
        x="Year",
        y="Annual CO₂ emissions"
    )
    plt.title("Global CO2 Emissions Over Time")
    plt.xlabel("Year")
    plt.ylabel("CO2 emissions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "global_trend.png")
    plt.close()

# 2. Top 10 countries in latest available year
countries = df[
    df["Code"].fillna("").str.len() == 3
].copy()

latest_year = countries["Year"].max()

latest = countries[
    countries["Year"] == latest_year
].nlargest(10, "Annual CO₂ emissions")

plt.figure(figsize=(12, 6))
sns.barplot(
    data=latest,
    x="Annual CO₂ emissions",
    y="Entity"
)
plt.title(f"Top 10 CO2 Emitting Countries ({latest_year})")
plt.xlabel("CO2 emissions")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "top_10_countries.png")
plt.close()

# 3. Emissions distribution
plt.figure(figsize=(10, 6))
sns.histplot(
    data=countries,
    x="Annual CO₂ emissions",
    bins=40
)
plt.title("Distribution of CO2 Emissions")
plt.xlabel("CO2 emissions")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "emissions_distribution.png")
plt.close()

print("EDA completed successfully!")
print("Latest year:", latest_year)
print("\nTop 10 emitting countries:")
print(latest[["Entity", "Annual CO₂ emissions"]])

print("\nCharts saved in:", FIGURE_DIR)
