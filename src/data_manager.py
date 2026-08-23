from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf


class DataManager:

    def __init__(self):
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_stock(self, ticker, period="15y"):

        print(f"Downloading {ticker}...")

        df = yf.download(
            ticker,
            period=period,
            auto_adjust=False,
            progress=False
        )

        if df.empty:
            raise Exception(f"No data found for {ticker}")

        # ------------------------------------------------
        # Fix: Flatten MultiIndex columns returned by yfinance
        # ------------------------------------------------
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Keep only the required columns
        required = [
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume"
        ]

        df = df[required]

        # Fill missing values
        df = df.ffill()

        path = self.data_dir / f"{ticker}.csv"

        df.to_csv(path)

        print(f"Saved -> {path}")

        return df

    def load_stock(self, ticker):

        path = self.data_dir / f"{ticker}.csv"

        # Download if file doesn't exist
        if not path.exists():
            return self.download_stock(ticker)

        # Refresh if older than one day
        modified = datetime.fromtimestamp(path.stat().st_mtime)

        if datetime.now() - modified > timedelta(days=1):
            print("Updating market data...")
            return self.download_stock(ticker)

        df = pd.read_csv(
            path,
            index_col=0,
            parse_dates=True
        )

        # Remove duplicate columns (if any)
        df = df.loc[:, ~df.columns.duplicated()]

        # Convert all columns to numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Fill missing values
        df = df.ffill().dropna()

        return df