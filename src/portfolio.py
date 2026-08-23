from .config import (
    INITIAL_CAPITAL,
    COMMISSION,
    SLIPPAGE
)


class Portfolio:

    def __init__(self):

        self.initial_cash = INITIAL_CAPITAL
        self.cash = INITIAL_CAPITAL

        self.shares = 0
        self.entry_price = None

        self.trade_history = []

    @property
    def in_position(self):

        return self.shares > 0

    def buy(self, price):

        if self.in_position:
            return

        execution_price = price * (1 + SLIPPAGE)

        qty = int(
            self.cash /
            (execution_price * (1 + COMMISSION))
        )

        if qty <= 0:
            return

        total_cost = qty * execution_price
        fee = total_cost * COMMISSION

        self.cash -= (total_cost + fee)

        self.shares = qty
        self.entry_price = execution_price

        self.trade_history.append({

            "Action": "BUY",
            "Price": execution_price,
            "Shares": qty,
            "Commission": fee,
            "Cash": self.cash

        })

    def sell(self, price):

        if not self.in_position:
            return

        execution_price = price * (1 - SLIPPAGE)

        proceeds = self.shares * execution_price
        fee = proceeds * COMMISSION

        self.cash += (proceeds - fee)

        self.trade_history.append({

            "Action": "SELL",
            "Price": execution_price,
            "Shares": self.shares,
            "Commission": fee,
            "Cash": self.cash

        })

        self.shares = 0
        self.entry_price = None

    def value(self, current_price):

        return self.cash + self.shares * current_price

    def summary(self, current_price):

        print("\n========== Portfolio ==========")

        print(f"Cash      : ${self.cash:,.2f}")
        print(f"Shares    : {self.shares}")
        print(f"Value     : ${self.value(current_price):,.2f}")

        print("===============================")
