import numpy as np

from ._data import matrix, paired


class MultinomialNB:
    """Additive smoothing and log-space scoring for nonnegative features."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y):
        x, y = paired(x, y)
        if self.alpha <= 0 or (x < 0).any():
            raise ValueError("Need positive smoothing and nonnegative features")
        self.classes_, counts = np.unique(y, return_counts=True)
        self.log_prior_ = np.log(counts / len(y))
        totals = np.stack([x[y == c].sum(axis=0) for c in self.classes_]) + self.alpha
        self.log_prob_ = np.log(totals / totals.sum(axis=1, keepdims=True))
        return self

    def predict(self, x):
        x = matrix(x, self.log_prob_.shape[1])
        if (x < 0).any():
            raise ValueError("Negative features are invalid")
        scores = x @ self.log_prob_.T + self.log_prior_
        return self.classes_[scores.argmax(axis=1)]
