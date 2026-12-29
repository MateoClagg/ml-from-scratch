import re
from collections import Counter
import numpy as np


def _tokens(doc):
    return re.findall(r"\w+", doc.lower())


class Vectorizer:
    """Dense text features for small corpora, with a fixed training vocabulary."""

    def __init__(self, mode="count"):
        if mode not in ("count", "binary", "tfidf"):
            raise ValueError("Choose binary, count or tfidf")
        self.mode = mode

    def fit(self, docs):
        frequencies = Counter()
        n = 0
        for doc in docs:
            frequencies.update(set(_tokens(doc)))
            n += 1
        if not frequencies:
            raise ValueError("Empty vocabulary")
        self.vocab_ = {w: i for i, w in enumerate(sorted(frequencies))}
        df = np.array([frequencies[w] for w in self.vocab_])
        self.idf_ = 1 + np.log((1 + n) / (1 + df))
        return self

    def transform(self, docs):
        docs = list(docs)
        x = np.zeros((len(docs), len(self.vocab_)))
        for row, doc in enumerate(docs):
            for word, count in Counter(_tokens(doc)).items():
                if word in self.vocab_:
                    x[row, self.vocab_[word]] = count
        if self.mode == "binary":
            return (x > 0).astype(float)
        if self.mode == "tfidf":
            return x / np.maximum(x.sum(axis=1, keepdims=True), 1) * self.idf_
        return x
