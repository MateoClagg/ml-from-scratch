import numpy as np

from ._data import matrix, paired


class LinearRegression:
    """Fit by least squares or gradient descent on half the mean squared error."""

    def __init__(self, solver="lstsq", steps=1000, rate=0.05):
        self.solver, self.steps, self.rate = solver, steps, rate

    def fit(self, x, y):
        x, y = paired(x, y)
        design = np.column_stack([np.ones(len(x)), x])
        self.losses_ = []
        if self.solver == "lstsq":
            weights = np.linalg.lstsq(design, y, rcond=None)[0]
        elif self.solver == "gd" and self.steps > 0 and self.rate > 0:
            weights = np.zeros(design.shape[1])
            for _ in range(self.steps):
                error = design @ weights - y
                self.losses_.append(np.mean(error**2) / 2)
                weights -= self.rate * (design.T @ error) / len(x)
                if not np.isfinite(weights).all():
                    raise FloatingPointError("Scale the features or lower the learning rate")
        else:
            raise ValueError("Use lstsq or gd with positive steps and rate")
        self.intercept_, self.coef_ = weights[0], weights[1:]
        return self

    def predict(self, x):
        return matrix(x, len(self.coef_)) @ self.coef_ + self.intercept_
