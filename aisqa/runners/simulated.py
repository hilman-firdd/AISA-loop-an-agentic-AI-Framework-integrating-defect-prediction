"""Simulated system under test for SMOKE TESTS ONLY.

It mimics the qualitative behavior assumed by the design (feedback raises
validity, coverage feedback raises coverage, defective methods can be
revealed). All numbers it produces are synthetic and MUST NOT be reported
as experimental results.
"""
from __future__ import annotations

import re

import numpy as np

from ..types import MethodInfo, Outcome, TestCase
from .base import Runner


class SimulatedRunner(Runner):
    def __init__(self, n_methods=60, defect_rate=0.15, seed=0):
        self.rng = np.random.default_rng(seed)
        self._methods, self._defective = [], set()
        line = 1
        for i in range(n_methods):
            n = int(self.rng.integers(8, 40))
            defective = self.rng.random() < defect_rate
            # metrics correlated with defectiveness (size, complexity, churn)
            loc = n * (1.6 if defective else 1.0) * self.rng.lognormal(0, 0.3)
            cc = max(1.0, loc / 6 * self.rng.lognormal(0, 0.3))
            churn = self.rng.poisson(6 if defective else 2)
            m = MethodInfo(id=f"Sim#m{i}", file="Sim.java", lines=set(range(line, line + n)),
                           source=f"int m{i}(int x) {{ /* {n} lines */ }}", class_name="sim.Sim",
                           metrics=[loc, cc, churn])
            line += n + 2
            self._methods.append(m)
            if defective:
                self._defective.add(m.id)
        self._by_id = {m.id: m for m in self._methods}
        self.runs = 0

    def methods(self):
        return self._methods

    def ground_truth(self):
        return set(self._defective)

    def _parse(self, code):
        t = re.search(r"target=(\S+)", code)
        fb = re.search(r"feedback=(\d)", code)
        kind = re.search(r"kind=(\w+)", code)
        return (t.group(1) if t else None, bool(fb and fb.group(1) == "1"),
                kind.group(1) if kind else "new")

    def run(self, test: TestCase) -> Outcome:
        self.runs += 1
        target, fb, kind = self._parse(test.code)
        m = self._by_id.get(target or test.target)
        p_valid = 0.55 + (0.25 if fb else 0.0) + (0.15 if kind == "patch" else 0.0)
        if self.rng.random() > p_valid:
            return Outcome("invalid", "error: cannot find symbol (simulated)")
        frac = self.rng.uniform(0.3, 0.7) + (0.2 if fb else 0.0)
        lines = sorted(m.lines)
        covered = {(m.file, ln) for ln in lines[: max(1, int(frac * len(lines)))]}
        if self.rng.random() < 0.04:
            return Outcome("flaky", "inconsistent outcome (simulated)", covered)
        if m.id in self._defective and self.rng.random() < 0.45 + (0.15 if fb else 0):
            return Outcome("failing", "AssertionError: expected <1> but was <0> (simulated)", covered)
        if m.id not in self._defective and self.rng.random() < 0.10:
            return Outcome("failing", "AssertionError: wrong oracle (simulated)", covered)
        return Outcome("passing", "", covered)

    def confirm_defect(self, test: TestCase) -> bool:
        return test.target in self._defective and "wrong oracle" not in test.message
