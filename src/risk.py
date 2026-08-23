class RiskManager:

    def __init__(
        self,
        stop_loss=0.05,
        take_profit=0.15,
        trailing_stop=0.05,
        position_size=0.50
    ):

        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.trailing_stop = trailing_stop
        self.position_size = position_size

        self.entry_price = None
        self.highest_price = None

    def enter(self, price):

        self.entry_price = price
        self.highest_price = price

    def update(self, price):

        if self.highest_price is None:
            return

        self.highest_price = max(
            self.highest_price,
            price
        )

    def should_exit(self, price):

        if self.entry_price is None:
            return False

        # Stop Loss
        if price <= self.entry_price * (1 - self.stop_loss):
            return True

        # Take Profit
        if price >= self.entry_price * (1 + self.take_profit):
            return True

        # Trailing Stop
        if price <= self.highest_price * (1 - self.trailing_stop):
            return True

        return False

    def reset(self):

        self.entry_price = None
        self.highest_price = None