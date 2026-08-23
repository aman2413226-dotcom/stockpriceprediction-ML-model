import json
from pathlib import Path

import joblib


class ModelSelector:

    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)

    def save_best_model(
        self,
        ticker,
        model,
        model_name,
        rmse,
        mae,
    ):

        model_path = self.model_dir / f"{ticker}_best.pkl"

        joblib.dump(
            model,
            model_path
        )

        metadata = {
            "ticker": ticker,
            "best_model": model_name,
            "rmse": float(rmse),
            "mae": float(mae),
        }

        with open(
            self.model_dir / f"{ticker}_metadata.json",
            "w",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=4,
            )

        print(f"\n✅ Best model saved -> {model_path}")

    def load_best_model(self, ticker):

        model_path = self.model_dir / f"{ticker}_best.pkl"

        return joblib.load(model_path)

    def load_metadata(self, ticker):

        with open(
            self.model_dir / f"{ticker}_metadata.json"
        ) as f:

            return json.load(f)