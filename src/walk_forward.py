from sklearn.model_selection import TimeSeriesSplit


class WalkForwardValidator:

    def __init__(
        self,
        n_splits=5
    ):
        self.cv = TimeSeriesSplit(
            n_splits=n_splits
        )

    def split(self, X):

        for train_idx, test_idx in self.cv.split(X):

            yield train_idx, test_idx