import numpy as np


def train_test_split(x_input, t_target, train_size=0.8):
    classes = np.unique(t_target)
    train_indices, test_indices = ([], [])
    rng = np.random.default_rng()
    for cls in classes:
        cls_indices = np.where(t_target == cls)[0]
        rng.shuffle(cls_indices)
        split_idx = int(len(cls_indices) * train_size)
        train_indices.append(cls_indices[:split_idx])
        test_indices.append(cls_indices[split_idx:])
    train_indices = np.concatenate(train_indices)
    test_indices = np.concatenate(test_indices)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    x_train = x_input[train_indices]
    t_train = t_target[train_indices]
    x_test = x_input[test_indices]
    t_test = t_target[test_indices]
    return (x_train, x_test, t_train, t_test)
