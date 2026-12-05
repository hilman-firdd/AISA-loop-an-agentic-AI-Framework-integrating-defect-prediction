"""Shared helpers for experiment scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aisqa.metrics import classification_metrics  # noqa: E402


def code_hash() -> str:
    """16-hex hash of all Python sources (aisqa/ and experiments/): stored in every cycle record so that
    pooled results can be mapped to the exact code that produced them (audit finding 5)."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(list((ROOT / "aisqa").rglob("*.py")) + list((ROOT / "experiments").glob("*.py"))):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def clone_dpa(base, online: bool):
    """Independent copy of a fitted DPA (weights, vocabulary, replay buffer) with its own online flag.
    The frozen, shared CodeBERT model is re-attached instead of being copied."""
    import copy
    bert = getattr(base, "bert", None)
    if bert is not None:
        base.bert = None
    try:
        c = copy.deepcopy(base)
    finally:
        if bert is not None:
            base.bert = bert
    if bert is not None:
        c.bert = bert
    c.online = online
    return c


def make_dpa(kind: str, online: bool, seed: int):
    if kind == "code":
        from aisqa.dpa.code_dpa import CodeDPA
        return CodeDPA(online=online, seed=seed)
    from aisqa.dpa.online import OnlineMetricDPA
    return OnlineMetricDPA(online=online, seed=seed)


def prediction_metrics(risk: dict, truth: set, threshold=0.5) -> dict:
    ids = list(risk)
    y = [int(i in truth) for i in ids]
    s = [risk[i] for i in ids]
    return classification_metrics(y, [int(v >= threshold) for v in s], s)


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")

    def __call__(self, rec: dict):
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
