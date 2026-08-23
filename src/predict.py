import joblib
from pathlib import Path

from .data_manager import DataManager
from .feature_engineering import FeatureEngineer

# ----------------------------
# Load ticker
# ----------------------------

ticker = input("Ticker: ").upper()

manager = DataManager()
engine = FeatureEngineer()

print("\nDownloading latest market data...\n")

df = manager.download_stock(ticker)

df = engine.create_features(df)

# ----------------------------
# Latest row
# ----------------------------

latest = df.iloc[-1]

current_price = latest["Adj Close"]

X = df.drop(columns=["Target"])

latest_features = X.iloc[[-1]]

# ----------------------------
# Load scaler
# ----------------------------

scaler_path = Path(f"models/{ticker}_scaler.pkl")

if not scaler_path.exists():

    raise FileNotFoundError(
        "Scaler not found. Train model first."
    )

scaler = joblib.load(scaler_path)

latest_scaled = scaler.transform(latest_features)

# ----------------------------
# Load model
# ----------------------------

model_path = Path(f"models/{ticker}_xgb.pkl")

if not model_path.exists():

    raise FileNotFoundError(
        "Model not found. Train first."
    )

from src.model_selector import ModelSelector

selector = ModelSelector()

model = selector.load_best_model(ticker)

pred_return = model.predict(latest_scaled)[0]

predicted_price = current_price * (1 + pred_return)

change = predicted_price - current_price

# ----------------------------
# Signal
# ----------------------------

if pred_return > 0.01:

    signal = "BUY"

elif pred_return < -0.01:

    signal = "SELL"

else:

    signal = "HOLD"

# ----------------------------
# Print
# ----------------------------

print("=" * 45)

print("QuantStockAI Prediction")

print("=" * 45)

print(f"Ticker           : {ticker}")

print(f"Current Price    : ${current_price:.2f}")

print(f"Expected Return  : {pred_return*100:.2f}%")

print(f"Tomorrow Price   : ${predicted_price:.2f}")

print(f"Expected Change  : ${change:.2f}")

print(f"Signal           : {signal}")

print("=" * 45)
