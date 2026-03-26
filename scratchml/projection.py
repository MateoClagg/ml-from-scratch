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


def LDA(x_data, t_data, c_classes):
    n_features = x_data.shape[1]
    mu_global = np.mean(x_data, axis=0)
    S_w = np.zeros((n_features, n_features))
    S_b = np.zeros((n_features, n_features))
    for cls in range(c_classes):
        x_cls = x_data[t_data == cls]
        mu_cls = np.mean(x_cls, axis=0)
        n_c = x_cls.shape[0]
        cls_diff = x_cls - mu_cls
        S_w += cls_diff.T @ cls_diff
        mu_diff = (mu_cls - mu_global).reshape(-1, 1)
        S_b += n_c * (mu_diff @ mu_diff.T)
    eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S_w) @ S_b)
    sorted_idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, sorted_idx]
    w = eigvecs[:, :c_classes - 1]
    return w
