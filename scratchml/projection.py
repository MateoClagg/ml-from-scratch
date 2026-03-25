import numpy as np


def CenterData(X):
    mean_x = np.mean(X, axis=1, keepdims=True)
    barX = X - mean_x
    return (barX, mean_x)


def InfoRecov(barX, mu):
    s = np.linalg.svd(barX, compute_uv=False)
    cumulative_variance = np.cumsum(s.flatten() ** 2)
    information_recovery = cumulative_variance / np.sum(s ** 2)
    k_keep = np.argmax(information_recovery >= mu) + 1
    return k_keep


def PCA(barX, mu):
    k = InfoRecov(barX, mu)
    U, _, _ = np.linalg.svd(barX, full_matrices=False)
    u_pca = U[:, :k]
    return (u_pca, k)


def DataProjection(barX, u_pca):
    Y_embed = u_pca.T @ barX
    return Y_embed
