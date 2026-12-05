"""Shared data structures."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MethodInfo:
    """A unit that receives a risk score (method or module)."""
    id: str                      # e.g. "org.apache.Foo#bar(int)"
    file: str                    # source file path (relative)
    lines: set[int]              # executable line numbers in `file`
    source: str = ""             # method source code
    class_name: str = ""         # fully qualified class name
    metrics: list[float] = field(default_factory=list)   # static/process metrics
    history: list[list[float]] = field(default_factory=list)  # temporal features


@dataclass
class TestCase:
    id: str
    target: str                  # MethodInfo.id
    code: str
    origin: str = "explore"      # explore | patch | regenerate
    attempts: int = 0
    status: str = "new"          # new | invalid | flaky | passing | failing | discarded
    message: str = ""
    covered: set = field(default_factory=set)   # {(file, line)}
    defect_revealing: bool | None = None


@dataclass
class Outcome:
    status: str                  # invalid | flaky | passing | failing
    message: str = ""
    covered: set = field(default_factory=set)


@dataclass
class Decision:
    """A corrective decision taken by the ROA (logged for RQ4 / audit)."""
    test_id: str
    situation: str               # invalid | wrong_oracle | flaky | defect_revealing
    action: str                  # patch | regenerate | discard | escalate
    rationale: str
