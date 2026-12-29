import numpy as np


def matrix(x, width=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or 0 in x.shape or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite samples-by-features matrix")
    if width is not None and x.shape[1] != width:
        raise ValueError(f"Expected {width} features")
    return x


def paired(x, y):
    x, y = matrix(x), np.asarray(y)
    if y.shape != (len(x),):
        raise ValueError("Provide one target per row")
    return x, y
