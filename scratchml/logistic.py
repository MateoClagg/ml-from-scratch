import numpy as np


def SS(data, x_train):
    training_mean = np.mean(x_train, axis=0)
    training_std = np.std(x_train, axis=0)
    ss_data = (data - training_mean) / training_std
    return ss_data


def Sigmoid(z):
    return 1.0 / (1.0 + np.exp(-1.0 * z))
