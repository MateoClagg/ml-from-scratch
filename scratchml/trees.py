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


def BuildTree(X, y, depth, max_depth, min_samples):
    if len(np.unique(y)) == 1:
        return {'leaf': True, 'prediction': y[0]}
    if depth >= max_depth or len(y) <= min_samples:
        labels, counts = np.unique(y, return_counts=True)
        pred = labels[np.argmax(counts)]
        return {'leaf': True, 'prediction': pred}
    best_f, best_t, best_IG = (None, None, -1)
    for f in range(X.shape[1]):
        sorted_unique = np.unique(X[:, f])
        thresholds = (sorted_unique[:-1] + sorted_unique[1:]) / 2
        for t in thresholds:
            mask = X[:, f] <= t
            y_left, y_right = (y[mask], y[~mask])
            gain = IG(y, y_left, y_right)
            if gain > best_IG:
                best_IG = gain
                best_f = f
                best_t = t
    if best_IG <= 0:
        labels, counts = np.unique(y, return_counts=True)
        pred = labels[np.argmax(counts)]
        return {'leaf': True, 'prediction': pred}
    split_mask = X[:, best_f] <= best_t
    X_left, X_right = (X[split_mask], X[~split_mask])
    y_left, y_right = (y[split_mask], y[~split_mask])
    left = BuildTree(X_left, y_left, depth + 1, max_depth, min_samples)
    right = BuildTree(X_right, y_right, depth + 1, max_depth, min_samples)
    return {'leaf': False, 'feature': best_f, 'threshold': best_t, 'left': left, 'right': right}


def DT_predict(node, d_sample):
    if node['leaf'] == True:
        return node['prediction']
    if d_sample[node['feature']] <= node['threshold']:
        return DT_predict(node['left'], d_sample)
    else:
        return DT_predict(node['right'], d_sample)


def accuracy(X_test, y_test, tree):
    error = []
    for i, sample in enumerate(X_test):
        pred = DT_predict(tree, sample)
        error.append(y_test[i] == pred)
    return sum(error) / len(error)


def RandomForest(X, y, numTrees, max_depth, min_samples):
    forest = []
    for i in range(numTrees):
        idx = np.random.choice(len(X), size=len(X), replace=True)
        X_boot = X[idx]
        y_boot = y[idx]
        forest.append(BuildTree(X_boot, y_boot, 0, max_depth, min_samples))
    return forest


def RF_predict(X_test, forest):
    predictions = []
    for sample in X_test:
        sample_votes = []
        for tree in forest:
            sample_votes.append(DT_predict(tree, sample))
        predictions.append(np.bincount(sample_votes).argmax())
    return predictions
