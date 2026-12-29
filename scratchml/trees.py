from dataclasses import dataclass
import numpy as np

from ._data import paired, matrix


def entropy(counts):
    """Compute entropy in bits along the last axis of a count array."""
    counts = np.asarray(counts, dtype=float)
    p = counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


@dataclass
class Split:
    feature: int
    threshold: float
    left: object
    right: object


def _grow(x, y, classes, depth, width, rng):
    counts = np.bincount(y, minlength=classes)
    if depth == 0 or counts.max() == len(y):
        return counts.argmax()
    best, choice = 0.0, None
    parent = entropy(counts)
    for j in rng.choice(x.shape[1], width, replace=False):
        order = x[:, j].argsort()
        values = x[order, j]
        cuts = np.flatnonzero(values[:-1] < values[1:])
        if not len(cuts):
            continue
        # One cumulative scan scores all valid splits in this feature.
        left = np.eye(classes)[y[order]].cumsum(axis=0)[cuts]
        frac = (cuts + 1) / len(y)
        gains = parent - frac * entropy(left) - (1 - frac) * entropy(counts - left)
        i = gains.argmax()
        if gains[i] > best:
            k = cuts[i]
            threshold = values[k] / 2 + values[k + 1] / 2
            if not values[k] <= threshold < values[k + 1]:
                threshold = values[k]
            best, choice = gains[i], (j, threshold)
    if choice is None:
        return counts.argmax()
    j, threshold = choice
    mask = x[:, j] <= threshold
    children = [_grow(x[m], y[m], classes, depth - 1, width, rng) for m in (mask, ~mask)]
    return Split(j, threshold, *children)


def _vote(node, row):
    while isinstance(node, Split):
        node = node.left if row[node.feature] <= node.threshold else node.right
    return node


class DecisionTree:
    def __init__(self, depth=6, seed=42):
        self.depth, self.seed = depth, seed

    def fit(self, x, y):
        x, y = paired(x, y)
        if not isinstance(self.depth, int) or self.depth < 0:
            raise ValueError("Depth must be a nonnegative integer")
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.width_ = x.shape[1]
        self.trees_ = self._build(x, encoded, np.random.default_rng(self.seed))
        return self

    def _build(self, x, y, rng):
        return [_grow(x, y, len(self.classes_), self.depth, self.width_, rng)]

    def predict(self, x):
        rows = matrix(x, self.width_)
        votes = [[_vote(tree, row) for tree in self.trees_] for row in rows]
        return self.classes_[[np.bincount(v).argmax() for v in votes]]


class RandomForest(DecisionTree):
    """Bootstrap rows per tree and sample floor(sqrt(features)) columns per node."""

    def __init__(self, trees=25, depth=6, seed=42):
        super().__init__(depth, seed)
        self.trees = trees

    def _build(self, x, y, rng):
        if self.trees < 1:
            raise ValueError("Provide at least one tree")
        forest = []
        for _ in range(self.trees):
            idx = rng.integers(len(y), size=len(y))
            forest.append(_grow(x[idx], y[idx], len(self.classes_), self.depth,
                                int(np.sqrt(self.width_)), rng))
        return forest
