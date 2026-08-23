import numpy as np


def annual_return(equity, trading_days=252):
    equity = np.asarray(equity)
    years = len(equity) / trading_days
    if years <= 0:
        return 0.0
    return (equity[-1] / equity[0]) ** (1 / years) - 1


def annual_volatility(equity, trading_days=252):
    equity = np.asarray(equity)
    returns = np.diff(equity) / equity[:-1]
    if len(returns) == 0:
        return 0.0
    return np.std(returns) * np.sqrt(trading_days)


def sortino_ratio(equity, trading_days=252):
    equity = np.asarray(equity)
    returns = np.diff(equity) / equity[:-1]

    downside = returns[returns < 0]

    if len(downside) == 0:
        return 0.0

    downside_std = np.std(downside)

    if downside_std == 0:
        return 0.0

    return (
        np.mean(returns)
        / downside_std
    ) * np.sqrt(trading_days)


def win_rate(trades):
    sells = [t for t in trades if t["Action"] == "SELL"]

    if len(sells) == 0:
        return 0.0

    wins = 0

    for trade in sells:
        if trade["Cash"] > 100000:
            wins += 1

    return wins / len(sells)


def profit_factor(trades):
    profits = []
    losses = []

    buy_price = None

    for trade in trades:

        if trade["Action"] == "BUY":
            buy_price = trade["Price"]

        elif trade["Action"] == "SELL" and buy_price is not None:

            pnl = trade["Price"] - buy_price

            if pnl >= 0:
                profits.append(pnl)
            else:
                losses.append(abs(pnl))

            buy_price = None

    if len(losses) == 0:
        return float("inf")

    return sum(profits) / sum(losses)