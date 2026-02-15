import numpy as np


def MSE(t_target, y_predicted):
    return sum((t_target - y_predicted) ** 2) / len(t_target)


def GradDescent(t_target, x_input, l_learning_rate):
    X = np.column_stack([np.ones(len(x_input)), x_input])
    w = np.zeros(len(X[1]))
    epochs = 100000
    for e in range(epochs):
        y_pred = X @ w
        err = t_target - y_pred
        loss = MSE(t_target, y_pred)
        dw_loss = -1 / len(X) * (X.T @ err)
        w -= l_learning_rate * dw_loss
        if e % 10000 == 0:
            print(f'Epoch: {e}, Loss: {loss}')
    return w


def LinRegression(X, t):
    X = np.column_stack([np.ones(len(X)), X])
    w = np.linalg.inv(X.T @ X) @ X.T @ t
    return w
