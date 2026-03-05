import numpy as np


def SS(data, x_train):
    training_mean = np.mean(x_train, axis=0)
    training_std = np.std(x_train, axis=0)
    ss_data = (data - training_mean) / training_std
    return ss_data


def Sigmoid(z):
    return 1.0 / (1.0 + np.exp(-1.0 * z))


def BinaryCrossEntropy(p, t):
    return -1.0 * np.sum(t * np.log(p + 1e-08) + (1 - t) * np.log(1 - p + 1e-08)) / len(p)


def gradientDescent(activation_func, cost_func, w, X, t, epochs, learning_rate):
    costs = []
    for e in range(epochs):
        z = X @ w
        p = activation_func(z)
        error = p - t
        cost = cost_func(p, t)
        dw = X.T @ error / len(X)
        w -= dw * learning_rate
        if e % 1000 == 0:
            costs.append((e, cost))
    return (w, costs)


def LogisticRegression(t_target, x_input, epochs, l_learning_rate):
    X = np.column_stack((np.ones(len(x_input)), x_input))
    w = np.zeros(len(X[0]))
    w, costs = gradientDescent(Sigmoid, BinaryCrossEntropy, w, X, t_target, epochs, l_learning_rate)
    return (w, costs)


def ClassificationRate(m_model_params, x_input, t_target):
    X = np.column_stack((np.ones(len(x_input)), x_input))
    z = X @ m_model_params
    p = Sigmoid(z)
    pred = np.where(p > 0.5, 1, 0)
    return np.sum(pred == t_target) / len(pred)


def Softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_z = np.exp(Z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def SoftmaxCrossEntropy(P, T_onehot):
    return -(1 / len(P)) * np.sum(T_onehot * np.log(P + 1e-08))


def LogRegMultClass(t_target, x_input, epochs, l_learning_rate):
    n, m = x_input.shape
    X = np.column_stack([np.ones(n), x_input])
    classes = np.unique(t_target)
    k = len(classes)
    T_onehot = np.zeros((n, k))
    for i, cls in enumerate(classes):
        T_onehot[t_target == cls, i] = 1
    W = np.zeros((m + 1, k))
    W, costs = gradientDescent(Softmax, SoftmaxCrossEntropy, W, X, T_onehot, epochs, l_learning_rate)
    return (W, costs, classes)


def ClassificationRateMultiClass(W, classes, x_input, t_target):
    X = np.column_stack((np.ones(len(x_input)), x_input))
    Z = X @ W
    p = Softmax(Z)
    pred = classes[np.argmax(p, axis=1)]
    return np.sum(pred == t_target) / len(t_target)
