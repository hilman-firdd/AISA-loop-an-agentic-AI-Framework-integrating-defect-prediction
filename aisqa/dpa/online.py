"""Lightweight online DPA over method metrics (no deep-learning dependency).

Used for smoke tests and as a fallback when PyTorch/CodeBERT are unavailable.
The online update uses confirmed labels from the ROA plus a replay buffer.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from ..types import MethodInfo


class OnlineMetricDPA:
    def __init__(self, online: bool = True, replay: int = 2000, seed: int = 0):
        self.online = online
        self.replay_size = replay
        self.rng = np.random.default_rng(seed)
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-3, class_weight="balanced",
                                 random_state=seed)
        self.scaler = StandardScaler()
        self.Xb, self.yb = [], []
        self.fitted = False

    def _x(self, methods):
        return np.log1p(np.clip(np.array([m.metrics for m in methods], float), 0, None))

    def fit(self, methods: list[MethodInfo], labels: list[int]):
        X = self._x(methods)
        self.scaler.fit(X)
        self.Xb, self.yb = list(X), list(labels)
        self.clf.fit(self.scaler.transform(X), labels)
        self.fitted = True

    def score(self, methods: list[MethodInfo]) -> dict[str, float]:
        if not self.fitted:
            return {m.id: 0.5 for m in methods}
        p = self.clf.predict_proba(self.scaler.transform(self._x(methods)))[:, 1]
        return {m.id: float(v) for m, v in zip(methods, p)}

    def update(self, methods: list[MethodInfo], labels: list[int]) -> bool:
        """Online update with confirmed labels; returns False if disabled."""
        if not self.online or not methods:
            return False
        X = list(self._x(methods))
        self.Xb += X
        self.yb += list(labels)
        if len(self.yb) > self.replay_size:
            keep = self.rng.choice(len(self.yb), self.replay_size, replace=False)
            self.Xb = [self.Xb[i] for i in keep]
            self.yb = [self.yb[i] for i in keep]
        Xs = self.scaler.transform(np.array(self.Xb))
        y = np.array(self.yb)
        if len(set(y)) < 2:
            return False
        idx = self.rng.permutation(len(y))
        for _ in range(3):
            self.clf.partial_fit(Xs[idx], y[idx])
        return True
