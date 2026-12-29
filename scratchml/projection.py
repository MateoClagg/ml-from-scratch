import numpy as np

from ._data import matrix, paired


class Projection:
    def transform(self, x):
        return (matrix(x, len(self.mean_)) - self.mean_) @ self.basis_


class PCA(Projection):
    """Retain the fewest axes that explain a specified fraction of variance."""

    def __init__(self, variance=0.95):
        self.variance = variance

    def fit(self, x):
        x = matrix(x)
        self.mean_ = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean_, full_matrices=False)
        if not 0 < self.variance <= 1 or not s[0]:
            raise ValueError("Expected nonzero variance and a target in (0, 1]")
        cumulative = np.cumsum(s**2)
        cumulative /= cumulative[-1]
        k = np.searchsorted(cumulative, self.variance) + 1
        self.basis_ = vt[:k].T
        self.retained_ = cumulative[k - 1]
        return self

    def inverse_transform(self, z):
        return matrix(z, self.basis_.shape[1]) @ self.basis_.T + self.mean_


class LDA(Projection):
    """Whiten regularized within-class scatter before solving a symmetric eigenproblem."""

    def __init__(self, ridge=1e-6):
        self.ridge = ridge

    def fit(self, x, y):
        x, y = paired(x, y)
        labels = np.unique(y)
        if len(labels) < 2 or self.ridge <= 0:
            raise ValueError("Need at least two classes and positive ridge")
        self.mean_ = x.mean(axis=0)
        within = self.ridge * np.eye(x.shape[1])
        between = np.zeros_like(within)
        for label in labels:
            group = x[y == label]
            center = group.mean(axis=0)
            delta = center - self.mean_
            within += (group - center).T @ (group - center)
            between += len(group) * np.outer(delta, delta)
        # For within = L L^T, solve the eigenproblem of L^-1 between L^-T.
        lower = np.linalg.cholesky(within)
        left = np.linalg.solve(lower, between)
        symmetric = np.linalg.solve(lower, left.T).T
        _, vectors = np.linalg.eigh(symmetric)
        top = vectors[:, ::-1][:, :len(labels) - 1]
        self.basis_ = np.linalg.solve(lower.T, top)
        return self
