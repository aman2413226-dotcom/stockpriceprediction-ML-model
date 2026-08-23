from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import joblib


class DataPreprocessor:

    def __init__(self):

        self.scaler = StandardScaler()

    def train_test_split(self, df, test_size=0.20):

        X = df.drop(columns=["Target"])
        y = df["Target"]

        split = int(len(df) * (1 - test_size))

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]

        y_train = y.iloc[:split]
        y_test = y.iloc[split:]

        return (
            X_train,
            X_test,
            y_train,
            y_test
        )

    def cv(self, n_splits=5):

        return TimeSeriesSplit(
            n_splits=n_splits
        )

    def scale(self, X_train, X_test):

        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test

    def save_scaler(self, path):

        joblib.dump(
            self.scaler,
            path
        )

    def load_scaler(self, path):

        self.scaler = joblib.load(path)

        return self.scaler