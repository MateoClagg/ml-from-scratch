import numpy as np


def train_classifier(X_train, y_train, **hyperparams):
    alpha = hyperparams.get('alpha', 1.0)
    X_train = np.clip(X_train, 0, None)
    classes, counts = np.unique(y_train, return_counts=True)
    class_priors = counts / len(y_train)
    log_priors = np.log(class_priors)
    log_likelihoods = np.zeros((5, 256))
    for cls_idx, k in enumerate(classes):
        class_mask = y_train == k
        word_counts = X_train[class_mask].sum(axis=0)
        total_words = X_train[class_mask].sum()
        log_likelihoods[cls_idx] = np.log(word_counts + alpha) - np.log(total_words + alpha * X_train.shape[1])
    model_params = {'log_priors': log_priors, 'log_likelihoods': log_likelihoods, 'classes': classes}
    return model_params


def predict_classifier(X_test, model_params):
    predictions = np.zeros(len(X_test))
    scores = X_test @ model_params['log_likelihoods'].T + model_params['log_priors']
    classes = model_params['classes']
    predictions = classes[scores.argmax(axis=1)]
    return predictions.astype(int)


def compute_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def compute_confusion_matrix(y_true, y_pred, n_classes=5):
    conf_matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        conf_matrix[int(true_label) - 1, int(pred_label) - 1] += 1
    return conf_matrix
