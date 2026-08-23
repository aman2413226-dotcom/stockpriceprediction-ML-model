from .model_factory import ModelFactory
from .model_selector import ModelSelector
from .model_benchmark import ModelBenchmark


class Trainer:

    def __init__(self):

        self.models = ModelFactory.get_models()

        self.selector = ModelSelector()

        self.benchmark = ModelBenchmark()

    def train(
        self,
        ticker,
        X_train,
        X_test,
        y_train,
        y_test,
    ):

        print("\nRunning Model Benchmark...\n")

        results = self.benchmark.evaluate(
            X_train,
            X_test,
            y_train,
            y_test
        )

        print(results)

        winner = results.iloc[0]

        model_name = winner["Model"]

        model = self.models[model_name]

        print(f"\n🏆 Winner : {model_name}")

        model.fit(
            X_train,
            y_train
        )

        self.selector.save_best_model(
            ticker=ticker,
            model=model,
            model_name=model_name,
            rmse=winner["RMSE"],
            mae=winner["MAE"],
        )

        return results