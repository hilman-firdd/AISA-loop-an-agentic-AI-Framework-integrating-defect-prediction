"""Baseline B4 (AINTMA-like): RL test-case prioritization of the existing suite.

Pointwise formulation in the spirit of Bagherzadeh et al. (2022): each test
class has features (historical failure rate, cycles since last failure,
normalized duration, cycles since last execution); a linear value function is
updated from the reward "test failed" after each CI cycle. No defect
prediction and no self-correction are involved.
"""
from __future__ import annotations

import glob
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def surefire_verdicts(module_dir: str | Path) -> dict[str, tuple[bool, float]]:
    """Parse target/surefire-reports/TEST-*.xml -> {class: (failed, seconds)}."""
    out = {}
    for f in glob.glob(str(Path(module_dir) / "target" / "surefire-reports" / "TEST-*.xml")):
        r = ET.parse(f).getroot()
        failed = int(r.get("failures", 0)) + int(r.get("errors", 0)) > 0
        out[r.get("name")] = (failed, float(r.get("time", 0) or 0))
    return out


class RLPrioritizer:
    def __init__(self, lr=0.1, eps=0.1, seed=0):
        self.w = np.array([1.0, -0.1, -0.1, 0.1, 0.0])
        self.lr, self.eps = lr, eps
        self.rng = np.random.default_rng(seed)
        self.hist: dict[str, dict] = {}

    def _f(self, t, dur, max_dur, cycle):
        h = self.hist.setdefault(t, {"runs": 0, "fails": 0, "last_fail": -99, "last_run": -99})
        return np.array([h["fails"] / max(1, h["runs"]), min(1.0, (cycle - h["last_fail"]) / 50),
                         dur / max(max_dur, 1e-9), min(1.0, (cycle - h["last_run"]) / 10), 1.0])

    def select(self, tests: dict[str, float], k: int, cycle: int) -> list[str]:
        max_dur = max(tests.values()) if tests else 1.0
        scores = {t: self._f(t, d, max_dur, cycle) @ self.w for t, d in tests.items()}
        ranked = sorted(scores, key=scores.get, reverse=True)
        chosen = ranked[:k]
        if self.rng.random() < self.eps and len(ranked) > k:   # epsilon exploration
            chosen[-1] = ranked[int(self.rng.integers(k, len(ranked)))]
        self._last = {t: self._f(t, tests[t], max_dur, cycle) for t in chosen}
        return chosen

    def update(self, failed: dict[str, bool], cycle: int):
        for t, x in self._last.items():
            r = 1.0 if failed.get(t) else 0.0
            self.w += self.lr * (r - x @ self.w) * x
            h = self.hist[t]
            h["runs"] += 1
            h["last_run"] = cycle
            if failed.get(t):
                h["fails"] += 1
                h["last_fail"] = cycle
