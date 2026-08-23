import joblib
import pandas as pd

from .data_manager import DataManager
from .feature_engineering import FeatureEngineer
from .strategy import TradingStrategy


class StockScanner:

    def __init__(self):

        self.manager = DataManager()
        self.engineer = FeatureEngineer()

    def scan(self, tickers):

        results = []

        for ticker in tickers:

            try:

                model = joblib.load(
                    f"models/{ticker}_xgb.pkl"
                )

                scaler = joblib.load(
                    f"models/{ticker}_scaler.pkl"
                )

                df = self.manager.load_stock(ticker)
                df = self.engineer.create_features(df)

                X = df.drop(columns=["Target"])

                latest = X.iloc[[-1]]

                latest_scaled = scaler.transform(latest)

                prediction = model.predict(
                    latest_scaled
                )[0]

                row = latest.iloc[0]

                signal = TradingStrategy().get_signal(
                    prediction,
                    row
                )

                results.append({

                    "Ticker": ticker,

                    "Price": round(
                        float(row["Adj Close"]),
                        2
                    ),

                    "Prediction %": round(
                        prediction * 100,
                        2
                    ),

                    "Signal": signal.name

                })

            except Exception:

                continue

        return pd.DataFrame(results)