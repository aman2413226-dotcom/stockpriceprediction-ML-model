import shap
import pandas as pd


class ModelExplainer:

    def __init__(self, model):

        self.model = model

        self.explainer = shap.TreeExplainer(
            self.model
        )

    def explain(self, X):

        values = self.explainer.shap_values(X)

        if len(X) == 1:

            importance = pd.DataFrame({
                "Feature": X.columns,
                "SHAP": values[0]
            })

        else:

            importance = pd.DataFrame({
                "Feature": X.columns,
                "SHAP": values.mean(axis=0)
            })

        importance["Abs"] = (
            importance["SHAP"].abs()
        )

        importance = (
            importance
            .sort_values(
                "Abs",
                ascending=False
            )
            .drop(
                columns="Abs"
            )
            .reset_index(drop=True)
        )

        return importance