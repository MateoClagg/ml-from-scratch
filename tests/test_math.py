"""Check model equations independently of downstream accuracy."""
import unittest
import numpy as np
from numpy.testing import assert_allclose

from scratchml import (LogisticRegression, MultinomialNB, Vectorizer,
                       word_embeddings, LDA)


class EquationTests(unittest.TestCase):
    def test_one_descent_step_against_central_differences(self):
        x = np.array([[1., -2.], [3., 0.], [-2., 1.], [0., 1.]])
        y = np.array([0, 1, 2, 1])
        design = np.column_stack([x, np.ones(len(x))])

        def cross_entropy(w):
            logits = design @ w
            return (np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(y)), y]).mean()

        eps = 1e-5
        gradient = np.zeros((3, 3))
        for i in np.ndindex(gradient.shape):
            perturbation = np.zeros_like(gradient)
            perturbation[i] = eps
            gradient[i] = (cross_entropy(perturbation) - cross_entropy(-perturbation)) / (2*eps)
        model = LogisticRegression(steps=1, rate=0.25).fit(x, y)
        assert_allclose(np.vstack([model.coef_, model.intercept_]), -0.25*gradient, atol=1e-10)

    def test_word_inner_products_at_full_rank(self):
        docs = ["snow snow ice", "ice rock", "snow rock"]
        counts = Vectorizer().fit(docs).transform(docs)
        vectors = word_embeddings(counts, dimensions=3)
        assert_allclose(vectors @ vectors.T, counts.T @ counts, atol=1e-12)

    def test_identical_word_context(self):
        docs = ["hated terrific", "hated terrific snow", "snow"]
        v = Vectorizer().fit(docs)
        z = word_embeddings(v.transform(docs))
        assert_allclose(z[v.vocab_["hated"]], z[v.vocab_["terrific"]], atol=1e-12)

    def test_smoothed_word_probabilities(self):
        nb = MultinomialNB().fit([[2, 1], [0, 2], [1, 0]], [0, 1, 0])
        assert_allclose(np.exp(nb.log_prob_), [[4/6, 2/6], [1/4, 3/4]])
        assert_allclose(np.exp(nb.log_prior_), [2/3, 1/3])

    def test_lda_whitens_regularized_scatter(self):
        x = np.array([[1, 2], [2, 4], [3, 0], [3, 1], [4, 2], [6, 1]])
        y = np.repeat([0, 1, 2], 2)
        w = LDA(ridge=0.01).fit(x, y).basis_
        residual = x - np.repeat(x.reshape(3, 2, 2).mean(axis=1), 2, axis=0)
        scatter = residual.T @ residual + 0.01*np.eye(2)
        assert_allclose(w.T @ scatter @ w, np.eye(2), atol=1e-12)
