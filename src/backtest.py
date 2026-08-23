from .backtest_engine import BacktestEngine
from .risk import RiskManager
from .performance import (
    annual_return,
    annual_volatility,
    sortino_ratio,
    win_rate,
    profit_factor,
)
from pathlib import Path

import joblib
import pandas as pd

from .data_manager import DataManager
from .feature_engineering import FeatureEngineer
from .preprocessing import DataPreprocessor
from .portfolio import Portfolio
from .strategy import TradingStrategy, Signal
from .metrics import cagr, sharpe, max_drawdown


# ==========================================
# INPUT
# ==========================================

ticker = input("Ticker: ").upper()

print("\nLoading model...\n")

# ==========================================
# LOAD MODEL
# ==========================================

from .model_selector import ModelSelector

selector = ModelSelector()

model = selector.load_best_model(ticker)

processor = DataPreprocessor()
processor.load_scaler(f"models/{ticker}_scaler.pkl")

manager = DataManager()
engine = FeatureEngineer()

# ==========================================
# LOAD DATA
# ==========================================

df = manager.load_stock(ticker)
df = engine.create_features(df)

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = processor.train_test_split(df)

prices = (
    df.iloc[len(X_train):]["Adj Close"]
    .reset_index(drop=True)
)

rows = (
    df.iloc[len(X_train):]
    .reset_index(drop=True)
)

# ==========================================
# SCALE TEST DATA
# ==========================================

X_test_scaled = processor.scaler.transform(X_test)

# ==========================================
# BACKTEST
# ==========================================

portfolio = Portfolio()

strategy = TradingStrategy()

risk = RiskManager()

engine = BacktestEngine(
    portfolio,
    strategy,
    risk,
    model,
    processor
)

print("Running Backtest...\n")

results = engine.run(
    X_test,
    rows
)

equity_curve = results["equity"]
signals = results["signals"]
predictions = results["predictions"]
portfolio = results["portfolio"]

print("Backtest Complete.\n")

# ==========================================
# PERFORMANCE
# ==========================================

equity = pd.Series(equity_curve)

total_return = (
    equity.iloc[-1] -
    portfolio.initial_cash
) / portfolio.initial_cash

years = len(equity) / 252

print("=" * 50)

print(f"Return        : {total_return:.2%}")

print(
    f"CAGR          : "
    f"{cagr(portfolio.initial_cash, equity.iloc[-1], years):.2%}"
)

print(
    f"Sharpe        : "
    f"{sharpe(equity):.2f}"
)

print(
    f"Drawdown      : "
    f"{max_drawdown(equity):.2%}"
)

print(
    f"Trades        : "
    f"{len(portfolio.trade_history)}"
)

print(
    f"Annual Return : "
    f"{annual_return(equity):.2%}"
)

print(
    f"Volatility    : "
    f"{annual_volatility(equity):.2%}"
)

print(
    f"Sortino Ratio : "
    f"{sortino_ratio(equity):.2f}"
)

print(
    f"Win Rate      : "
    f"{win_rate(portfolio.trade_history):.2%}"
)

pf = profit_factor(portfolio.trade_history)

if pf == float("inf"):
    print("Profit Factor : ∞")
else:
    print(f"Profit Factor : {pf:.2f}")

print("=" * 50)

# ==========================================
# SAVE REPORTS
# ==========================================

reports = Path("reports")
reports.mkdir(exist_ok=True)

pd.DataFrame(
    portfolio.trade_history
).to_csv(
    reports / f"trades_{ticker}.csv",
    index=False
)

pd.DataFrame({
    "Price": prices,
    "Prediction": predictions,
    "Signal": signals,
    "Portfolio": equity_curve
}).to_csv(
    reports / f"equity_curve_{ticker}.csv",
    index=False
)

print("\nReports saved successfully.")