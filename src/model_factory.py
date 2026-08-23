from xgboost import XGBRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)


class ModelFactory:

    @staticmethod
    def get_models():

        return {

            "XGBoost": XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                random_state=42,
            ),

            "Random Forest": RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),

            "Extra Trees": ExtraTreesRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),

            "Gradient Boosting": GradientBoostingRegressor(
                random_state=42
            ),

        }