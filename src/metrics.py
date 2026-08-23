import numpy as np


def max_drawdown(equity):
    """
    Calculate Maximum Drawdown.
    Returns a negative percentage.
    """

    equity = np.asarray(equity, dtype=float)

    running_max = np.maximum.accumulate(equity)

    drawdown = (equity - running_max) / running_max

    return drawdown.min()


def cagr(initial_value, final_value, years):
    """
    Compound Annual Growth Rate.
    """

    if years <= 0:
        return 0.0

    if initial_value <= 0:
        return 0.0

    return (final_value / initial_value) ** (1 / years) - 1


def sharpe(equity, risk_free_rate=0.0):
    """
    Annualized Sharpe Ratio.
    """

    equity = np.asarray(equity, dtype=float)

    returns = np.diff(equity) / equity[:-1]

    if len(returns) == 0:
        return 0.0

    excess_returns = returns - (risk_free_rate / 252)

    std = np.std(excess_returns)

    if std == 0:
        return 0.0

    return np.sqrt(252) * np.mean(excess_returns) / std
