"""Coordinator: allocates the testing budget across agents.

RLCoordinator implements proximal policy optimization (PPO, clipped surrogate)
with a linear-softmax actor and a linear critic in NumPy, so it runs without
deep-learning dependencies. State, actions and reward follow Eqs. (1)-(2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ACTIONS = ["explore", "repair", "retrain"]


def state_features(cov, invalid_rate, fail_rate, unc_risk, budget_frac, n_pending_repair) -> np.ndarray:
    """s_k = (C_k, v_k, f_k, mean risk of uncovered methods, b_k) + bias + repair queue."""
    return np.array([cov / 100.0, invalid_rate, fail_rate, unc_risk, budget_frac,
                     min(1.0, n_pending_repair / 10.0), 1.0])


class StaticCoordinator:
    """Baseline B3: fixed budget split, no learning."""

    def __init__(self, explore_frac=0.7, retrain_every=0, retrain_when_pending=False):
        self.explore_frac = explore_frac
        self.retrain_every = retrain_every
        self.retrain_when_pending = retrain_when_pending
        self.k = 0

    def act(self, s: np.ndarray, mask: np.ndarray) -> int:
        self.k += 1
        if self.retrain_when_pending and mask[2]:
            return 2
        if self.retrain_every and self.k % self.retrain_every == 0 and mask[2]:
            return 2
        want = 0 if (self.k % 10) < self.explore_frac * 10 else 1
        return want if mask[want] else int(np.argmax(mask))

    def record(self, *a, **k):
        pass

    def end_episode(self, *a, **k):
        return {}


class RLCoordinator:
    def __init__(self, n_features=7, lr_actor=0.05, lr_critic=0.05, clip=0.2, gamma=0.99,
                 lam=0.95, epochs=4, entropy=0.01, seed=0, train=True):
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_features, len(ACTIONS)))     # actor
        self.v = np.zeros(n_features)                      # critic
        self.lr_a, self.lr_c, self.clip = lr_actor, lr_critic, clip
        self.gamma, self.lam, self.epochs, self.ent = gamma, lam, epochs, entropy
        self.train = train
        self.buf: list[tuple] = []

    def _pi(self, s, mask):
        z = s @ self.W
        z = np.where(mask, z, -1e9)
        z = z - z.max()
        p = np.exp(z) * mask
        return p / p.sum()

    def act(self, s: np.ndarray, mask: np.ndarray) -> int:
        p = self._pi(s, mask)
        a = int(self.rng.choice(len(ACTIONS), p=p)) if self.train else int(np.argmax(p))
        self._last = (s, a, p[a], mask)
        return a

    def record(self, reward: float):
        s, a, logp_old, mask = self._last
        self.buf.append((s, a, logp_old, mask, reward))

    def end_episode(self, terminal_reward: float = 0.0) -> dict:
        if not self.buf:
            return {}
        if terminal_reward:
            s, a, p, m, r = self.buf[-1]
            self.buf[-1] = (s, a, p, m, r + terminal_reward)
        S = np.array([b[0] for b in self.buf])
        A = np.array([b[1] for b in self.buf])
        P_old = np.array([b[2] for b in self.buf])
        M = np.array([b[3] for b in self.buf])
        R = np.array([b[4] for b in self.buf])
        V = S @ self.v
        # generalized advantage estimation
        adv, gae = np.zeros(len(R)), 0.0
        for t in reversed(range(len(R))):
            nv = V[t + 1] if t + 1 < len(R) else 0.0
            delta = R[t] + self.gamma * nv - V[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae
        ret = adv + V
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        if self.train:
            for _ in range(self.epochs):
                gW = np.zeros_like(self.W)
                for s, a, p_old, m, A_t in zip(S, A, P_old, M, adv):
                    pi = self._pi(s, m)
                    ratio = pi[a] / max(p_old, 1e-12)
                    clipped = (A_t > 0 and ratio > 1 + self.clip) or (A_t < 0 and ratio < 1 - self.clip)
                    onehot = np.eye(len(ACTIONS))[a]
                    dlogp = np.outer(s, onehot - pi)            # grad of log pi(a|s)
                    if not clipped:
                        gW += A_t * ratio * dlogp
                    # entropy bonus gradient
                    logp = np.log(np.clip(pi, 1e-12, 1))
                    H_grad = -np.outer(s, pi * (logp + 1) - pi * (pi * (logp + 1)).sum())
                    gW += self.ent * H_grad
                self.W += self.lr_a * gW / len(S)
                # critic: gradient descent on squared error
                err = (S @ self.v) - ret
                self.v -= self.lr_c * (S.T @ err) / len(S)
        stats = {"steps": len(R), "return": float(R.sum()),
                 "action_freq": {ACTIONS[i]: int((A == i).sum()) for i in range(len(ACTIONS))}}
        self.buf = []
        return stats

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps({"W": self.W.tolist(), "v": self.v.tolist()}))

    def load(self, path: str | Path):
        d = json.loads(Path(path).read_text())
        self.W, self.v = np.array(d["W"]), np.array(d["v"])
