import numpy as np
import pandas as pd
import ta


class FeatureEngineer:

    def __init__(self):
        pass

    def create_features(self, df):

        data = df.copy()

        # =============================
        # Trend Indicators
        # =============================

        for period in [5, 10, 20, 50, 100, 200]:

            data[f"SMA_{period}"] = ta.trend.sma_indicator(
                data["Adj Close"], window=period
            )

            data[f"EMA_{period}"] = ta.trend.ema_indicator(
                data["Adj Close"], window=period
            )

        # =============================
        # RSI
        # =============================

        data["RSI"] = ta.momentum.rsi(
            data["Adj Close"], window=14
        )

        # =============================
        # MACD
        # =============================

        data["MACD"] = ta.trend.macd(data["Adj Close"])
        data["MACD_SIGNAL"] = ta.trend.macd_signal(data["Adj Close"])
        data["MACD_DIFF"] = ta.trend.macd_diff(data["Adj Close"])

        # =============================
        # ATR
        # =============================

        data["ATR"] = ta.volatility.average_true_range(
            high=data["High"],
            low=data["Low"],
            close=data["Close"]
        )

        # =============================
        # Bollinger Bands
        # =============================

        bb = ta.volatility.BollingerBands(data["Adj Close"])

        data["BB_HIGH"] = bb.bollinger_hband()
        data["BB_LOW"] = bb.bollinger_lband()
        data["BB_MID"] = bb.bollinger_mavg()
        data["BB_WIDTH"] = bb.bollinger_wband()

        # =============================
        # ADX
        # =============================

        data["ADX"] = ta.trend.adx(
            data["High"],
            data["Low"],
            data["Close"]
        )

        # =============================
        # OBV
        # =============================

        data["OBV"] = ta.volume.on_balance_volume(
            data["Close"],
            data["Volume"]
        )
        # =============================
        # Volume Features
        # =============================

        data["Volume_SMA_20"] = (
             data["Volume"]
             .rolling(20)
             .mean()
             )

        data["Volume_Ratio"] = (
            data["Volume"] /
            data["Volume_SMA_20"]
            )

        # =============================
        # Returns
        # =============================

        data["Return_1"] = data["Adj Close"].pct_change()

        data["Return_5"] = data["Adj Close"].pct_change(5)

        data["Return_10"] = data["Adj Close"].pct_change(10)

        data["Return_20"] = data["Adj Close"].pct_change(20)

        # =============================
        # Log Return
        # =============================

        data["Log_Return"] = np.log(
            data["Adj Close"] /
            data["Adj Close"].shift(1)
        )

        # =============================
        # Rolling Volatility
        # =============================

        for w in [7, 14, 21, 30]:

            data[f"Volatility_{w}"] = (
                data["Return_1"]
                .rolling(w)
                .std()
            )

        # =============================
        # Candlestick Features
        # =============================

        data["Body"] = (
            data["Close"] - data["Open"]
        )

        data["Range"] = (
            data["High"] - data["Low"]
        )

        data["Upper_Wick"] = (
            data["High"] -
            data[["Open", "Close"]].max(axis=1)
        )

        data["Lower_Wick"] = (
            data[["Open", "Close"]].min(axis=1)
            - data["Low"]
        )

        # =============================
        # Time Features
        # =============================

        data["DayOfWeek"] = data.index.dayofweek

        data["Month"] = data.index.month

        data["Quarter"] = data.index.quarter

        # =============================
        # Lag Features
        # =============================

        for lag in range(1, 31):

            data[f"Lag_{lag}"] = (
                data["Adj Close"].shift(lag)
            )

        # =============================
        # Tomorrow Price
        # =============================

        # ===================================
# Tomorrow Return (%)
# ===================================

        data["Target"] = (
        data["Adj Close"].shift(-1)
    -   data["Adj Close"]
         ) / data["Adj Close"]

        # Remove NaNs

        data.dropna(inplace=True)

        return data
