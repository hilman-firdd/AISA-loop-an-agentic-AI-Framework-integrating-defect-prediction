"""Metric variant of the Defect Prediction Agent (DPA) and classic baselines.

The NASA MDP / PROMISE datasets contain only static code metrics, so the
structural (AST-GAT) and semantic (CodeBERT) encoders cannot be applied.
The metric variant encodes the metrics with a multilayer perceptron.
Class imbalance is handled by random oversampling inside the training fold
only, so no information leaks into the test fold.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def _log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def oversample(X, y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return X, y
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(minority, size=len(majority) - len(minority), replace=True)
    idx = np.concatenate([majority, minority, extra])
    rng.shuffle(idx)
    return X[idx], y[idx]


class OversampledClassifier(BaseEstimator, ClassifierMixin):
    """Wraps an estimator; oversamples the minority class before fitting."""

    def __init__(self, estimator=None, random_state=0):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        Xr, yr = oversample(np.asarray(X), np.asarray(y), rng)
        self.model_ = clone(self.estimator).fit(Xr, yr)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_metric_dpa(seed: int = 0):
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                        max_iter=300, early_stopping=True, n_iter_no_change=15,
                        random_state=seed)
    pipe = make_pipeline(FunctionTransformer(_log1p_nonneg), StandardScaler(), mlp)
    return OversampledClassifier(pipe, random_state=seed)


def make_baselines(seed: int = 0) -> dict:
    return {
        "Logistic regression": make_pipeline(
            FunctionTransformer(_log1p_nonneg), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Naive Bayes": OversampledClassifier(
            make_pipeline(FunctionTransformer(_log1p_nonneg), GaussianNB()), random_state=seed),
        "Random forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=2,
            n_jobs=2, random_state=seed),
    }
