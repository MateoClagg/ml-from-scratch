import numpy as np

from ._data import matrix, paired


def softmax(logits):
    z = matrix(logits)
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class LogisticRegression:
    """Multinomial logistic regression, including two-class problems."""

    def __init__(self, steps=500, rate=0.1):
        self.steps, self.rate = steps, rate

    def fit(self, x, y):
        x, y = paired(x, y)
        self.classes_, index = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2 or self.steps < 1 or self.rate <= 0:
            raise ValueError("Need two or more classes and positive steps and rate")
        targets = np.eye(len(self.classes_))[index]
        self.coef_ = np.zeros((x.shape[1], len(self.classes_)))
        self.intercept_ = np.zeros(len(self.classes_))
        for _ in range(self.steps):
            error = self.predict_proba(x) - targets
            self.coef_ -= self.rate * (x.T @ error) / len(x)
            self.intercept_ -= self.rate * error.mean(axis=0)
        return self

    def predict_proba(self, x):
        return softmax(matrix(x, len(self.coef_)) @ self.coef_ + self.intercept_)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
