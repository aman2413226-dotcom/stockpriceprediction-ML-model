import json
import pandas as pd
import matplotlib.pyplot as plt

with open("models/metadata.json", "r") as f:
    metadata = json.load(f)

rows = []

for ticker, info in metadata.items():

    rows.append({
        "Ticker": ticker,
        "RMSE": info["RMSE"],
        "MAE": info["MAE"],
        "Features": info["Features"]
    })

df = pd.DataFrame(rows)

df = df.sort_values("RMSE")

print("\n==============================")
print("Model Leaderboard")
print("==============================")
print(df)

plt.figure(figsize=(10,5))

plt.bar(df["Ticker"], df["RMSE"])

plt.title("RMSE Comparison")

plt.ylabel("RMSE")

plt.tight_layout()

plt.savefig("reports/model_comparison.png", dpi=300)

plt.show()

df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nSaved:")
print("reports/model_comparison.csv")
print("reports/model_comparison.png")
