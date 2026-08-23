import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

from .model_factory import ModelFactory


class ModelBenchmark:

    def __init__(self):
        self.models = ModelFactory.get_models()

    def evaluate(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ):

        results = []

        for name, model in self.models.items():

            print(f"Training {name}...")

            model.fit(X_train, y_train)

            pred = model.predict(X_test)

            import math
            rmse = math.sqrt(
                mean_squared_error(
                    y_test,
                    pred
                    )
                )

            mae = mean_absolute_error(
                y_test,
                pred
            )

            results.append({
                "Model": name,
                "RMSE": rmse,
                "MAE": mae
            })

        results = pd.DataFrame(results)

        results = results.sort_values(
            "RMSE"
        ).reset_index(drop=True)

        return results