"""Runner interface: the bridge between agents and a system under test (SUT)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import MethodInfo, Outcome, TestCase


class Runner(ABC):
    @abstractmethod
    def methods(self) -> list[MethodInfo]:
        """Candidate methods/modules that receive a risk score."""

    @abstractmethod
    def run(self, test: TestCase) -> Outcome:
        """Compile and execute a test in the sandbox (buggy/current version)."""

    @abstractmethod
    def confirm_defect(self, test: TestCase) -> bool:
        """True if the failing test reveals a real defect (e.g. passes on the fixed version)."""

    def implicated_methods(self, test: TestCase) -> list[str]:
        """Methods to label as defective when a defect-revealing test is found."""
        return [test.target]

    def ground_truth(self) -> set[str] | None:
        """Defective method ids (evaluation only; never shown to the agents)."""
        return None

    def cleanup(self) -> None:
        pass
