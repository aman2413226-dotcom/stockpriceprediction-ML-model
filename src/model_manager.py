from pathlib import Path
import json
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
)


class ModelManager:

    def __init__(self):

        self.model = None

        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)

        self.metadata_file = self.model_dir / "metadata.json"

    def train(self, X_train, y_train):
        """
        Train a new XGBoost model.
        """

        self.model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X_train, y_train)

    def retrain(self, X_train, y_train):
        """
        Retrain the final model on the complete training dataset.
        """

        self.train(X_train, y_train)

    def predict(self, X):

        return self.model.predict(X)

    def evaluate(self, y_true, y_pred):

        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)

        return rmse, mae

    def save(self, ticker):

        joblib.dump(
            self.model,
            self.model_dir / f"{ticker}_xgb.pkl"
        )

    def load(self, ticker):

        self.model = joblib.load(
            self.model_dir / f"{ticker}_xgb.pkl"
        )

    def save_metadata(self, ticker, rmse, mae, features):

        data = {}

        if self.metadata_file.exists():

            try:

                with open(self.metadata_file, "r") as f:
                    data = json.load(f)

            except (json.JSONDecodeError, FileNotFoundError):

                data = {}

        data[ticker] = {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "Features": len(features)
        }

        with open(self.metadata_file, "w") as f:

            json.dump(
                data,
                f,
                indent=4
            )
