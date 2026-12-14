
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "reports" / "model_comparison.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model comparison results
df = pd.read_csv(CSV_PATH)

# Compare baseline and machine learning models using RMSE
plt.figure(figsize=(10, 6))

bars = plt.bar(
    df["Model"],
    df["RMSE"]
)

plt.title("Model vs Baseline Performance Comparison")
plt.xlabel("Models")
plt.ylabel("RMSE (Lower is Better)")
plt.xticks(rotation=15)
plt.grid(axis="y", linestyle="--", alpha=0.4)

# Display RMSE values above bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:,.0f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()

output_path = OUTPUT_DIR / "model_vs_baseline.png"
plt.savefig(output_path, dpi=300)
plt.close()

print("Model comparison visualization created successfully!")
print("Saved to:", output_path)
