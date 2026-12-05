"""Review and Optimization Agent (ROA): micro-level corrective decisions."""
from __future__ import annotations

from ..types import Decision, TestCase


class ReviewOptimizationAgent:
    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.log: list[Decision] = []

    def decide(self, test: TestCase) -> Decision:
        """Map a classified outcome to a corrective action (Section 3.4)."""
        if test.status == "invalid":
            if test.attempts < self.max_attempts:
                d = Decision(test.id, "invalid", "patch", "compile/set-up error; patch with compiler feedback")
            else:
                d = Decision(test.id, "invalid", "discard", f"still invalid after {test.attempts} attempts")
        elif test.status == "flaky":
            d = Decision(test.id, "flaky", "discard", "inconsistent outcome over reruns; quarantine")
        elif test.status == "failing" and test.defect_revealing:
            d = Decision(test.id, "defect_revealing", "escalate", "fails on buggy, passes on fixed")
        elif test.status == "failing":
            if test.attempts < self.max_attempts:
                d = Decision(test.id, "wrong_oracle", "regenerate", "failure not attributable to a defect")
            else:
                d = Decision(test.id, "wrong_oracle", "discard", "oracle could not be repaired")
        else:
            d = Decision(test.id, "passing", "keep", "valid passing test")
        self.log.append(d)
        return d
