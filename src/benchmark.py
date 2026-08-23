import pandas as pd


class Benchmark:

    @staticmethod
    def buy_hold(prices):

        initial = float(prices.iloc[0])
        final = float(prices.iloc[-1])

        return (final - initial) / initial

    @staticmethod
    def strategy(equity):

        initial = float(equity.iloc[0])
        final = float(equity.iloc[-1])

        return (final - initial) / initial

    @staticmethod
    def comparison(strategy_return, buy_hold_return):

        return pd.DataFrame({

            "Strategy": [
                "QuantStockAI",
                "Buy & Hold"
            ],

            "Return %": [
                round(strategy_return * 100, 2),
                round(buy_hold_return * 100, 2)
            ]

        })