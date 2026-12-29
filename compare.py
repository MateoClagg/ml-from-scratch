"""Optional reference models use scikit-learn. All candidate fits use scratchml."""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression as ReferenceLogistic
from sklearn.tree import DecisionTreeClassifier

from scratchml import (DecisionTree, LDA, LogisticRegression, PCA, RandomForest,
                       stratified_split)


def compare(x, y):
    models = [
        ("Softmax", LogisticRegression(), ReferenceLogistic(C=1, max_iter=1000)),
        ("Tree", DecisionTree(), DecisionTreeClassifier(criterion="entropy", max_depth=6,
                                                        random_state=42)),
        ("Forest", RandomForest(), RandomForestClassifier(criterion="entropy", max_depth=6,
                                                          n_estimators=25, random_state=42)),
    ]
    results = {name: [] for name, *_ in models}
    for seed in range(10):
        train, test = stratified_split(y, test_fraction=0.25, seed=seed)
        mean, std = x[train].mean(axis=0), x[train].std(axis=0)
        z = (x - mean) / np.where(std == 0, 1, std)
        for name, ours, reference in models:
            results[name].append([
                np.mean(model.fit(z[train], y[train]).predict(z[test]) == y[test])
                for model in (ours, reference)
            ])
    print("Rows per split:", len(train), len(test))
    for name, scores in results.items():
        print(name, "mean (%)", np.round(np.mean(scores, axis=0)*100, 2),
              "std (pp)", np.round(np.std(scores, axis=0)*100, 2))


def low_variance_signal():
    # A high-variance nuisance axis and a low-variance class signal.
    rng = np.random.default_rng(42)
    y = np.repeat([0, 1], 500)
    x = np.column_stack([rng.normal(0, 10, len(y)), y + rng.normal(0, 0.1, len(y))])
    tr, te = stratified_split(y)
    pca, lda = PCA(0.95).fit(x[tr]), LDA().fit(x[tr], y[tr])
    print(f"PCA retained {pca.retained_:.2%}")
    results = {}
    for name, projection in [("PCA", pca), ("LDA", lda)]:
        z = projection.transform(x)
        z /= z[tr].std(axis=0)
        pred = LogisticRegression().fit(z[tr], y[tr]).predict(z[te])
        accuracy = np.mean(pred == y[te])
        print(name, f"{accuracy:.1%}")
        results[name] = z[te, 0], accuracy
    return y[te], results


if __name__ == "__main__":
    compare(*load_wine(return_X_y=True))
    low_variance_signal()
