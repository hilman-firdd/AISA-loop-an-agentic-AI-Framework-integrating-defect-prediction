"""AISQA-Loop orchestration for one CI cycle (Algorithm 1 of the manuscript).

Configurations (Table 3) are expressed with LoopConfig flags:
  B2  single-shot LLM         : use_dpa=False, exec_feedback=False, use_roa=False, coordinator='none'
  B3  multi-agent without RL  : use_dpa=False, exec_feedback=True,  use_roa=True,  coordinator='static'
  A1  without online update   : online_update=False
  A2  without exec feedback   : exec_feedback=False
  AISQA-Loop                  : all True, coordinator='rl'
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .agents.coordinator import ACTIONS, RLCoordinator, StaticCoordinator, state_features
from .agents.roa import ReviewOptimizationAgent
from .agents.tga import TestGenerationAgent
from .runners.base import Runner
from .types import TestCase


@dataclass
class LoopConfig:
    name: str = "AISQA-Loop"
    use_dpa: bool = True
    online_update: bool = True
    exec_feedback: bool = True
    use_roa: bool = True
    coordinator: str = "rl"          # rl | static | none
    budget: int = 30                 # LLM-call units per CI cycle
    max_attempts: int = 3
    alpha: float = 1.0               # reward weights, Eq. (2)
    beta: float = 1.0
    gamma: float = 0.5
    lam: float = 0.02
    eta: float = 1.0


PRESETS = {
    "B2": dict(name="B2 Single-shot LLM", use_dpa=False, online_update=False, exec_feedback=False,
               use_roa=False, coordinator="none"),
    "B3": dict(name="B3 Multi-agent without RL", use_dpa=False, online_update=False,
               exec_feedback=True, use_roa=True, coordinator="static"),
    "A1": dict(name="A1 Without online update", online_update=False),
    "A2": dict(name="A2 Without execution feedback", exec_feedback=False),
    "FULL": dict(name="AISQA-Loop"),
    # reviewer M1: same DPA, online update, feedback and repair as FULL; fixed schedule instead of PPO;
    # RETRAIN is taken as soon as a label is pending (the same rule a greedy allocator would use)
    "FS": dict(name="FULL-static allocator", coordinator="static_retrain"),
}


def make_config(key: str, **over) -> LoopConfig:
    return LoopConfig(**{**PRESETS[key], **over})


@dataclass
class CycleResult:
    config: str
    n_tests: int = 0
    outcomes: list = field(default_factory=list)
    coverage: float = 0.0
    defect_detected: bool = False
    detection_step: int | None = None
    detection_time_s: float | None = None
    detected_methods: list = field(default_factory=list)
    risk_before: dict = field(default_factory=dict)
    llm_calls: int = 0
    decisions: list = field(default_factory=list)
    action_freq: dict = field(default_factory=dict)
    wall_time_s: float = 0.0

    @property
    def valid_ratio(self) -> float:
        return 100.0 * sum(o != "invalid" for o in self.outcomes) / max(1, len(self.outcomes))

    def to_dict(self):
        d = asdict(self)
        d["valid_ratio"] = self.valid_ratio
        return d


def run_cycle(runner: Runner, cfg: LoopConfig, tga: TestGenerationAgent, dpa=None,
              coordinator=None, log=None) -> CycleResult:
    t0 = time.time()
    calls0 = tga.llm.calls
    methods = runner.methods()
    by_id = {m.id: m for m in methods}
    total_lines = sum(len(m.lines) for m in methods) or 1
    # coverage is measured over the candidate methods' lines (the denominator above);
    # runners such as Cobertura/JaCoCo also report field initialisers, signatures, other
    # classes, ... which must not enter the numerator (otherwise coverage can exceed 100%)
    universe = {(m.file, l) for m in methods for l in m.lines}
    risk = dpa.score(methods) if (cfg.use_dpa and dpa is not None) else {m.id: 0.5 for m in methods}
    res = CycleResult(config=cfg.name, risk_before=dict(risk))

    roa = ReviewOptimizationAgent(cfg.max_attempts) if cfg.use_roa else None
    if coordinator is None:
        coordinator = StaticCoordinator() if cfg.coordinator == "static" else None
    covered: set = set()
    tests_on: dict[str, int] = {m.id: 0 for m in methods}
    feedback: dict[str, list[str]] = {m.id: [] for m in methods}
    repair_queue: list[tuple[TestCase, str]] = []
    pending_labels: list[str] = []
    detected: list[str] = []
    actions = {a: 0 for a in ACTIONS}
    budget = cfg.budget
    step = 0

    def uncovered(mid):
        m = by_id[mid]
        return [l for l in m.lines if (m.file, l) not in covered]

    def pick_target():
        best, best_s = None, -1.0
        for m in methods:
            unc = len(uncovered(m.id)) / max(1, len(m.lines))
            s = risk[m.id] * (0.1 + unc) / (1 + tests_on[m.id])
            if s > best_s:
                best, best_s = m, s
        return best

    while budget > 0:
        cov = 100.0 * len(covered) / total_lines
        inval = (sum(o == "invalid" for o in res.outcomes) / len(res.outcomes)) if res.outcomes else 0.0
        fail = (sum(o == "failing" for o in res.outcomes) / len(res.outcomes)) if res.outcomes else 0.0
        unc_ids = [m.id for m in methods if uncovered(m.id)]
        unc_risk = float(np.mean([risk[i] for i in unc_ids])) if unc_ids else 0.0
        s = state_features(cov, inval, fail, unc_risk, budget / cfg.budget, len(repair_queue))
        mask = np.array([True, bool(repair_queue) and roa is not None,
                         bool(pending_labels) and cfg.use_dpa and cfg.online_update and dpa is not None])
        a = 0 if coordinator is None else coordinator.act(s, mask)
        actions[ACTIONS[a]] += 1
        budget -= 1
        step += 1
        before = (cov, len(detected), inval)

        test = None
        if a == 0:                                   # explore
            m = pick_target()
            fb = " | ".join(feedback[m.id][-3:]) if cfg.exec_feedback else ""
            test = tga.generate(m, risk[m.id], fb, uncovered(m.id) if cfg.exec_feedback else None)
            tests_on[m.id] += 1
        elif a == 1:                                 # repair
            old, kind = repair_queue.pop(0)
            m = by_id[old.target]
            test = (tga.patch(old, m, old.message) if kind == "patch"
                    else tga.regenerate_oracle(old, m, old.message))
        else:                                        # retrain DPA online
            ms = [by_id[i] for i in pending_labels if i in by_id]
            if dpa.update(ms, [1] * len(ms)):
                risk = dpa.score(methods)
            pending_labels = []

        if test is not None:
            out = runner.run(test)
            test.status, test.message, test.covered = out.status, out.message, out.covered
            if out.status == "failing":
                test.defect_revealing = runner.confirm_defect(test)
            covered |= out.covered & universe
            res.outcomes.append(out.status)
            res.n_tests += 1
            if test.defect_revealing:
                for mid in runner.implicated_methods(test):
                    if mid not in detected:
                        detected.append(mid)
                        pending_labels.append(mid)
                if not res.defect_detected:
                    res.defect_detected = True
                    res.detection_step = step
                    res.detection_time_s = time.time() - t0
            if cfg.exec_feedback and out.status != "passing":
                feedback[test.target].append(f"{out.status}: {out.message.strip()[:300]}")
            if roa is not None:
                d = roa.decide(test)
                res.decisions.append(asdict(d))
                if d.action in ("patch", "regenerate"):
                    repair_queue.append((test, d.action))
            if log:
                log({"step": step, "action": ACTIONS[a], "test": test.id, "target": test.target,
                     "status": test.status, "defect_revealing": test.defect_revealing})

        cov_after = 100.0 * len(covered) / total_lines
        inval_after = (sum(o == "invalid" for o in res.outcomes) / len(res.outcomes)) if res.outcomes else 0.0
        dD = sum(risk.get(mid, 0.5) for mid in detected[before[1]:])
        r = (cfg.alpha * (cov_after - before[0]) / 100.0 + cfg.beta * dD
             - cfg.gamma * (inval_after - before[2]) - cfg.lam * 1.0)
        if coordinator is not None:
            coordinator.record(r)

    if coordinator is not None:
        ttd = (res.detection_step / cfg.budget) if res.defect_detected else 1.0
        coordinator.end_episode(-cfg.eta * ttd)
    # labels found after the last retrain are kept for the next cycle
    if cfg.use_dpa and cfg.online_update and dpa is not None and pending_labels:
        ms = [by_id[i] for i in pending_labels]
        dpa.update(ms, [1] * len(ms))

    res.coverage = 100.0 * len(covered) / total_lines
    res.detected_methods = sorted(detected)
    res.llm_calls = tga.llm.calls - calls0
    res.action_freq = actions
    res.wall_time_s = time.time() - t0
    return res


def make_coordinator(cfg: LoopConfig, seed=0):
    if cfg.coordinator == "rl":
        return RLCoordinator(seed=seed)
    if cfg.coordinator == "static":
        return StaticCoordinator()
    if cfg.coordinator == "static_retrain":
        return StaticCoordinator(retrain_when_pending=True)
    return None
