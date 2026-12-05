"""Test Generation Agent (TGA): risk-guided, execution-aware test generation."""
from __future__ import annotations

import itertools

from ..llm import LLMClient, extract_code
from ..types import MethodInfo, TestCase

SYSTEM = ("You are a senior Java test engineer. You write a single compilable JUnit 4 test "
          "class that exercises the target method and asserts its specified behavior. "
          "Return only one ```java code block.")

_counter = itertools.count()


def _class_header(method: MethodInfo, test_class: str) -> str:
    pkg = method.class_name.rsplit(".", 1)[0] if "." in method.class_name else ""
    return (f"Package: {pkg or '(default)'}\nTest class name: {test_class}\n"
            f"Test method name: testGenerated (exactly one @Test method)\n")


class TestGenerationAgent:
    def __init__(self, llm: LLMClient, use_feedback: bool = True, max_feedback_chars: int = 1500):
        self.llm = llm
        self.use_feedback = use_feedback
        self.max_fb = max_feedback_chars

    def new_test_class(self) -> str:
        return f"AisqaGenTest{next(_counter)}"

    def generate(self, method: MethodInfo, risk: float, feedback: str = "",
                 uncovered: list[int] | None = None) -> TestCase:
        test_class = self.new_test_class()
        fb = feedback[: self.max_fb] if (self.use_feedback and feedback) else "none"
        unc = (", ".join(map(str, sorted(uncovered)[:60]))
               if (self.use_feedback and uncovered) else "not provided")
        prompt = (
            f"TARGET_ID: {method.id}\nClass under test: {method.class_name}\n"
            f"Predicted defect risk: {risk:.2f}\n{_class_header(method, test_class)}\n"
            f"Target method source:\n```java\n{method.source}\n```\n"
            f"Uncovered lines of the target method: {unc}\n"
            f"EXECUTION FEEDBACK from previous tests on this method: {fb}\n\n"
            "Write a test that drives execution through the uncovered lines and checks the "
            "behavior implied by the method's contract, names and documentation. Avoid "
            "repeating the failure causes listed in the feedback.")
        code = extract_code(self.llm.complete(SYSTEM, prompt))
        return TestCase(id=test_class, target=method.id, code=code, origin="explore")

    def patch(self, test: TestCase, method: MethodInfo, error: str) -> TestCase:
        prompt = (f"TARGET_ID: {method.id}\nFix the test so that it compiles and runs. "
                  f"Keep class name {test.id} and method testGenerated.\n"
                  f"Error output:\n{error[: self.max_fb]}\n\nTest:\n```java\n{test.code}\n```\n"
                  f"Target method:\n```java\n{method.source}\n```")
        code = extract_code(self.llm.complete(SYSTEM, prompt))
        return TestCase(id=test.id, target=test.target, code=code, origin="patch",
                        attempts=test.attempts + 1)

    def regenerate_oracle(self, test: TestCase, method: MethodInfo, failure: str) -> TestCase:
        prompt = (f"TARGET_ID: {method.id}\nFix the test: the assertion is probably wrong "
                  f"(the failure is not caused by a defect). Re-derive the expected values "
                  f"from the method's contract. Keep class name {test.id}.\n"
                  f"Failure:\n{failure[: self.max_fb]}\n\nTest:\n```java\n{test.code}\n```\n"
                  f"Target method:\n```java\n{method.source}\n```")
        code = extract_code(self.llm.complete(SYSTEM, prompt))
        return TestCase(id=test.id, target=test.target, code=code, origin="regenerate",
                        attempts=test.attempts + 1)
