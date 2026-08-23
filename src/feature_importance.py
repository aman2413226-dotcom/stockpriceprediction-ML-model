import joblib
import pandas as pd
import matplotlib.pyplot as plt

from .data_manager import DataManager
from .feature_engineering import FeatureEngineer
from .preprocessing import DataPreprocessor

ticker = input("Ticker: ").upper()

print("\nLoading model...")

model = joblib.load(f"models/{ticker}_xgb.pkl")

manager = DataManager()
engine = FeatureEngineer()
processor = DataPreprocessor()

df = manager.load_stock(ticker)
df = engine.create_features(df)

X_train, X_test, _, _ = processor.split_data(df)

feature_names = X_train.columns.tolist()

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 Features\n")
print(importance.head(20))

plt.figure(figsize=(10, 8))

plt.barh(
    importance["Feature"][:20][::-1],
    importance["Importance"][:20][::-1]
)

plt.xlabel("Importance")
plt.title(f"{ticker} Feature Importance")

plt.tight_layout()

plt.savefig(
    f"reports/{ticker}_feature_importance.png",
    dpi=300
)

plt.show()

importance.to_csv(
    f"reports/{ticker}_feature_importance.csv",
    index=False
)

print("\nSaved:")
print(f"reports/{ticker}_feature_importance.png")
print(f"reports/{ticker}_feature_importance.csv")
