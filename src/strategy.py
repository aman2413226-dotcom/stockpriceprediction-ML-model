from enum import Enum

from .config import BUY_THRESHOLD, SELL_THRESHOLD


class Signal(Enum):
    BUY = 1
    HOLD = 0
    SELL = -1


class TradingStrategy:

    def __init__(
        self,
        buy_threshold=BUY_THRESHOLD,
        sell_threshold=SELL_THRESHOLD,
    ):

        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

    def get_signal(self, prediction, row):

        price = row["Adj Close"]
        sma20 = row["SMA_20"]
        rsi = row["RSI"]

        if (
            prediction >= self.buy_threshold
            and price > sma20
            and rsi < 75
        ):
            return Signal.BUY

        if (
            prediction <= self.sell_threshold
            and price < sma20
        ):
            return Signal.SELL

        return Signal.HOLD
