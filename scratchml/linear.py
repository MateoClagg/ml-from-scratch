import numpy as np


def MSE(t_target, y_predicted):
    return sum((t_target - y_predicted) ** 2) / len(t_target)
