import optuna


class StrategyOptimizer:

    def __init__(self):

        self.best_params = None

    def objective(self, trial):

        stop_loss = trial.suggest_float(
            "stop_loss",
            0.02,
            0.10
        )

        take_profit = trial.suggest_float(
            "take_profit",
            0.05,
            0.25
        )

        trailing_stop = trial.suggest_float(
            "trailing_stop",
            0.02,
            0.10
        )

        buy_threshold = trial.suggest_float(
            "buy_threshold",
            0.005,
            0.05
        )

        sell_threshold = trial.suggest_float(
            "sell_threshold",
            -0.05,
            -0.005
        )

        position_size = trial.suggest_float(
            "position_size",
            0.20,
            1.00
        )

        # Placeholder score
        score = (
            take_profit
            - stop_loss
            - abs(sell_threshold)
            + buy_threshold
            + position_size
        )

        return score

    def optimize(self, n_trials=100):

        study = optuna.create_study(
            direction="maximize"
        )

        study.optimize(
            self.objective,
            n_trials=n_trials
        )

        self.best_params = study.best_params

        print("\n========== BEST PARAMETERS ==========\n")

        for k, v in self.best_params.items():

            print(f"{k:<18}: {v:.4f}")

        print("\nBest Score:", study.best_value)

        return study