import numpy as np


def stratified_split(y, test_fraction=0.2, seed=42):
    """Return shuffled train and test indices with every class in both sets."""
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or not 0 < test_fraction < 1:
        raise ValueError("Expected a label vector and a fraction between 0 and 1")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == label))
        if len(idx) < 2:
            raise ValueError("Each class needs two or more samples")
        cut = min(len(idx) - 1, max(1, round(len(idx) * test_fraction)))
        test.extend(idx[:cut])
        train.extend(idx[cut:])
    return rng.permutation(train), rng.permutation(test)
