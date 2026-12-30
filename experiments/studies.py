"""Small held-out experiments. CSV paths are optional and remain local."""
import csv
from pathlib import Path

import numpy as np
from scratchml import (DecisionTree, LinearRegression, LogisticRegression,
                       MultinomialNB, RandomForest, Vectorizer, stratified_split,
                       word_embeddings)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def regression(path=None):
    rng = np.random.default_rng(7)
    if path:
        data = rows(path)
        x = np.array([float(r["Critic Score"]) for r in data])
        y = np.array([float(r["Audience Score"]) for r in data])
    else:
        x = rng.uniform(0, 100, 250)
        y = 20 + .65*x + rng.normal(0, 9, len(x))
    test, train = np.split(rng.permutation(len(x)), [len(x)//5])
    z = ((x - x[train].mean()) / x[train].std())[:, None]
    result = {}
    for method in ("gd", "lstsq"):
        model = LinearRegression(method).fit(z[train], y[train])
        result[method] = round(float(np.mean((model.predict(z[test])-y[test])**2)**.5), 4)
        if method == "gd":
            result["half_mse"] = [round(float(model.losses_[i]), 3) for i in (0, 25, -1)]
    return result


def classifiers(path=None):
    if path:
        data = rows(path)
        x = np.array([[float(r[k]) for k in ("Pclass", "SibSp", "Parch")] +
                      [float(r["Sex"] == "female")] for r in data])
        y = np.array([int(r["Survived"]) for r in data])
    else:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(600, 4))
        y = (x[:, 0]**2 + x[:, 1]**2 < 1.5).astype(int)
    tr, te = stratified_split(y)
    std = x[tr].std(axis=0)
    z = (x - x[tr].mean(axis=0)) / np.where(std > 0, std, 1)
    models = {"linear": LogisticRegression(), "shallow": DecisionTree(depth=2),
              "deep": DecisionTree(depth=9), "forest": RandomForest()}
    result = {}
    for name, estimator in models.items():
        estimator.fit(z[tr], y[tr])
        result[name] = [round(float(np.mean(estimator.predict(z[i]) == y[i])), 4)
                        for i in (tr, te)]
    return result


def reviews(path=None):
    if path:
        data = rows(path)
        docs = [row["review_text"] for row in data]
        labels = np.array([int(row["rating"]) for row in data])
    else:
        docs = [f"{quality} {item} {extra}" for quality in ("poor", "great")
                for item in ("grip", "fit", "finish", "value", "comfort")
                for extra in ("today", "on snow", "on ice", "again")]
        labels = np.repeat([1, 5], len(docs)//2)
    rng = np.random.default_rng(33)
    groups = [np.array_split(rng.permutation(np.flatnonzero(labels == c)), 5)
              for c in np.unique(labels)]
    scores = {m: [] for m in ("binary", "count", "tfidf", "original_idf")}
    for fold in range(5):
        te = np.concatenate([parts[fold] for parts in groups])
        tr = np.setdiff1d(np.arange(len(labels)), te)
        train, test = ([docs[j] for j in idx] for idx in (tr, te))
        for mode in scores:
            encoder = Vectorizer("tfidf" if mode == "original_idf" else mode).fit(train)
            if mode == "original_idf":
                # Compare the notebook weighting with smoothed IDF on the same rows.
                df = Vectorizer("binary").fit(train).transform(train).sum(axis=0)
                encoder.idf_ = np.maximum(0, np.log(len(train) / (1 + df)))
            model = MultinomialNB().fit(encoder.transform(train), labels[tr])
            pred = model.predict(encoder.transform(test))
            scores[mode].append(round(float(np.mean(labels[te] == pred)), 4))
    return scores


def context():
    docs = ["hated terrific", "hated terrific snow", "snow ice", "ice"]
    v = Vectorizer().fit(docs)
    z = word_embeddings(v.transform(docs))
    return float(np.linalg.norm(z[v.vocab_["hated"]] - z[v.vocab_["terrific"]]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for option in ("movies", "passengers", "reviews"):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    print("Regression:", regression(args.movies))
    print("Train / test accuracy:", classifiers(args.passengers))
    print("Five-fold accuracy:", reviews(args.reviews))
    print("Word distance:", context())
