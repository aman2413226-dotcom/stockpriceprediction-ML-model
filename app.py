from src.sentiment import TechnicalSentiment
from src.model_selector import ModelSelector

selector = ModelSelector()
from src.benchmark import Benchmark
from src.scanner import StockScanner
from src.explain import ModelExplainer
from src.equity_chart import equity_chart
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.data_manager import DataManager
from src.feature_engineering import FeatureEngineer
from src.strategy import TradingStrategy
from src.charts import price_chart

from src.metrics import (
    cagr,
    sharpe,
    max_drawdown,
)

from src.performance import (
    annual_return,
    annual_volatility,
    sortino_ratio,
)

# --------------------------------------------------
# Streamlit Config
# --------------------------------------------------

st.set_page_config(
    page_title="QuantStockAI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 QuantStockAI")
st.write("AI-Powered Stock Prediction Platform")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

ticker = st.sidebar.text_input(
    "Ticker",
    "AAPL"
).upper()


predict = st.sidebar.button("Predict")
st.sidebar.markdown("---")

scan_market = st.sidebar.button(
    "📊 Scan Market"
)

try:
    metadata = selector.load_metadata(ticker)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 AI Model")

    st.sidebar.success(
        metadata["best_model"]
    )

    st.sidebar.write(
        f"RMSE : {metadata['rmse']:.5f}"
    )

    st.sidebar.write(
        f"MAE  : {metadata['mae']:.5f}"
    )

except FileNotFoundError:
    pass

# --------------------------------------------------
# Load Backtest Report
# --------------------------------------------------

equity_path = f"reports/equity_curve_{ticker}.csv"

if os.path.exists(equity_path):
    equity_df = pd.read_csv(equity_path)
else:
    equity_df = None

# --------------------------------------------------
# Market Scanner
# --------------------------------------------------

if scan_market:

    st.header("📊 AI Market Scanner")

    watchlist = [
        "AAPL",
        "MSFT",
        "NVDA",
        "META",
        "GOOG",
        "AMZN",
        "TSLA",
        "AMD",
        "NFLX"
    ]

    scanner = StockScanner()

    with st.spinner("Scanning market..."):

        results = scanner.scan(watchlist)

    if len(results):

        results = results.sort_values(
            "Prediction %",
            ascending=False
        )

        def color_signal(val):

            if val == "BUY":
                return "background-color:#00aa00;color:white"

            if val == "SELL":
                return "background-color:#aa0000;color:white"

            return "background-color:#ffaa00;color:black"

        st.dataframe(
            results.style.applymap(
                color_signal,
                subset=["Signal"]
            ),
            use_container_width=True
        )

        st.success(
            f"Scanned {len(results)} stocks successfully."
        )

    else:

        st.warning(
            "No trained models found."
        )
if predict:

    try:

        # -----------------------------------------
        # Load Model
        # -----------------------------------------

        model = selector.load_best_model(ticker)

        metadata = selector.load_metadata(ticker)

        scaler = joblib.load(
            f"models/{ticker}_scaler.pkl"
        )

        # -----------------------------------------
        # Load Latest Data
        # -----------------------------------------

        manager = DataManager()
        engineer = FeatureEngineer()

        df = manager.load_stock(ticker)
        df = engineer.create_features(df)

        X = df.drop(columns=["Target"])

        latest = X.iloc[[-1]]

        latest_scaled = scaler.transform(latest)

        prediction = model.predict(
            latest_scaled
        )[0]
        explainer = ModelExplainer(model)
        importance = explainer.explain(latest)

        # -----------------------------------------
        # Strategy
        # -----------------------------------------

        strategy = TradingStrategy()

        row = latest.iloc[0]

        signal = strategy.get_signal(
            prediction,
            row
        )
        sentiment = TechnicalSentiment()
        market_mood, sentiment_score = sentiment.analyze(row)

        # -----------------------------------------
        # Prices
        # -----------------------------------------

        current_price = float(row["Adj Close"])

        tomorrow_price = current_price * (
            1 + prediction
        )

        expected_return = prediction * 100

        # -----------------------------------------
        # Top Metrics
        # -----------------------------------------

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Current Price",
            f"${current_price:.2f}"
        )

        col2.metric(
            "Tomorrow Price",
            f"${tomorrow_price:.2f}"
        )

        col3.metric(
            "Expected Return",
            f"{expected_return:.2f}%"
        )

        if signal.name == "BUY":
            col4.success("🟢 BUY")

        elif signal.name == "SELL":
            col4.error("🔴 SELL")

        else:
            col4.warning("🟡 HOLD")

        st.divider()
        st.subheader("📊 Market Sentiment")
        c1, c2 = st.columns(2)

        if market_mood == "Bullish":
            c1.success("🟢 Bullish")
        elif market_mood == "Bearish":
            c1.error("🔴 Bearish")
        else:
            c1.warning("🟡 Neutral")
            c2.metric(
                "Sentiment Score",
                sentiment_score
                )
        # -----------------------------------------
        # Market Indicators
        # -----------------------------------------

        st.subheader("Latest Market Indicators")

        info1, info2, info3 = st.columns(3)

        info1.metric(
            "RSI",
            f"{row['RSI']:.2f}"
        )

        info2.metric(
            "SMA 20",
            f"${row['SMA_20']:.2f}"
        )

        info3.metric(
            "Adj Close",
            f"${row['Adj Close']:.2f}"
        )

        st.divider()

        # -----------------------------------------
        # Candlestick Chart
        # -----------------------------------------

        st.subheader("Interactive Candlestick Chart")

        chart_df = df.tail(120)

        st.plotly_chart(
            price_chart(chart_df),
            use_container_width=True
        )
         # -----------------------------------------
         # AI Explainability
         # -----------------------------------------
         # import plotly.express as px
        st.divider()
        st.subheader("🧠 AI Explainability")
        st.write(
            "Top features influencing today's prediction"
            )
        fig = px.bar(
            importance.head(10),
            x="SHAP",
            y="Feature",
            orientation="h",
            title="Top 10 Feature Contributions",
            color="SHAP",
            color_continuous_scale="RdYlGn"
            )
        fig.update_layout(
            template="plotly_dark",
            yaxis=dict(autorange="reversed"),
            height=500,
            coloraxis_showscale=False
            )

        st.plotly_chart(
            fig,
            use_container_width=True
            )

        with st.expander("View SHAP Values"):
            st.dataframe(
                importance,
                use_container_width=True
                )
        # -----------------------------------------
        # Strategy Performance
        # -----------------------------------------

        if equity_df is not None:

            st.divider()

            st.subheader("📈 Strategy Performance")

            equity = equity_df["Portfolio"]
            prices = equity_df["Price"]
            strategy_return = Benchmark.strategy(equity)
            buyhold_return = Benchmark.buy_hold(prices)

            benchmark_df = Benchmark.comparison(
                strategy_return,
                buyhold_return
                )

            total_return = (
                equity.iloc[-1] - equity.iloc[0]
            ) / equity.iloc[0]

            years = len(equity) / 252

            c1, c2, c3 = st.columns(3)

            with c1:

                st.metric(
                    "Total Return",
                    f"{total_return:.2%}"
                )

                st.metric(
                    "CAGR",
                    f"{cagr(equity.iloc[0], equity.iloc[-1], years):.2%}"
                )

            with c2:

                st.metric(
                    "Sharpe Ratio",
                    f"{sharpe(equity):.2f}"
                )

                st.metric(
                    "Sortino Ratio",
                    f"{sortino_ratio(equity):.2f}"
                )

            with c3:

                st.metric(
                    "Max Drawdown",
                    f"{max_drawdown(equity):.2%}"
                )

                st.metric(
                    "Annual Return",
                    f"{annual_return(equity):.2%}"
                )

            st.divider()

            # -----------------------------------------
            # Portfolio Growth
            # -----------------------------------------
            st.divider()

            st.subheader("🏆 Benchmark Comparison")

            fig = px.bar(
                benchmark_df,
                x="Strategy",
                y="Return %",
                color="Strategy",
                text="Return %",
                title="Strategy vs Buy & Hold"
                )

            fig.update_layout(
                template="plotly_dark",
                height=450,
                showlegend=False
                )

            st.plotly_chart(
                fig,
                use_container_width=True
                )
            st.subheader("💰 Portfolio Growth")

            st.plotly_chart(
                equity_chart(equity_df),
                use_container_width=True
            )

        # -----------------------------------------
        # Benchmark Result
        # -----------------------------------------
        difference = strategy_return - buyhold_return

        if difference > 0:

            st.success(
                f"QuantStockAI outperformed Buy & Hold by {difference:.2%}"
                )

        else:
            st.warning(
                f"Buy & Hold outperformed QuantStockAI by {abs(difference):.2%}"
                )

        # -----------------------------------------
        # Success
        # -----------------------------------------

        st.success(
            "Prediction completed successfully."
        )
    except FileNotFoundError:

        st.error(
            f"""
Model for {ticker} not found.

Run:

python -m src.train
"""
        )
    except Exception as e:

     st.exception(e)