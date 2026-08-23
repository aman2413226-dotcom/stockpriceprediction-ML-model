class BacktestEngine:

    def __init__(
        self,
        portfolio,
        strategy,
        risk,
        model,
        processor,
    ):

        self.portfolio = portfolio
        self.strategy = strategy
        self.risk = risk
        self.model = model
        self.processor = processor

    def run(
        self,
        X_test,
        rows,
    ):

        X_test_scaled = self.processor.scaler.transform(
            X_test
        )

        equity_curve = []
        predictions = []
        signals = []

        for i in range(len(X_test_scaled)):

            prediction = self.model.predict(
                X_test_scaled[i].reshape(1, -1)
            )[0]

            row = rows.iloc[i]

            price = row["Adj Close"]

            self.risk.update(price)

            signal = self.strategy.get_signal(
                prediction,
                row
            )

            if signal.name == "BUY":

                if self.portfolio.shares == 0:

                    self.portfolio.buy(price)

                    self.risk.enter(price)

            elif signal.name == "SELL":

                self.portfolio.sell(price)

                self.risk.reset()

            if self.portfolio.shares > 0:

                if self.risk.should_exit(price):

                    self.portfolio.sell(price)

                    self.risk.reset()

            predictions.append(prediction)
            signals.append(signal.name)

            equity_curve.append(
                self.portfolio.value(price)
            )

        return {
            "equity": equity_curve,
            "signals": signals,
            "predictions": predictions,
            "portfolio": self.portfolio
        }