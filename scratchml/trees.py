import numpy as np


def Entropy(y):
    if len(y) == 0:
        return 0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return -np.sum(p * np.log2(p + 1e-12))


def C_Entropy(y_left, y_right):
    n = len(y_left) + len(y_right)
    return len(y_left) / n * Entropy(y_left) + len(y_right) / n * Entropy(y_right)


def IG(y, y_left, y_right):
    return Entropy(y) - C_Entropy(y_left, y_right)
