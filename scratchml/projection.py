import numpy as np


def CenterData(X):
    mean_x = np.mean(X, axis=1, keepdims=True)
    barX = X - mean_x
    return (barX, mean_x)
