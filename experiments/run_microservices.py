"""RQ3 + RQ4: lifecycle replay on the microservice systems.

For each historical defect the CI pipeline is replayed: starting at the
defect-introducing time, one CI cycle runs every `ci_interval_hours` until
the release horizon. Detection time = (cycle index + fraction of the cycle
budget used) * interval. Undetected defects are censored at the horizon
(Kaplan-Meier) and count as escaped (defect escape rate).

Configurations: B1 (existing suite + quality gate), B3, B4 (RL prioritization
of the existing suite), FULL. B4 needs per-test results of the existing suite,
which are obtained with `suite_cmd` and the Surefire XML reports.

    python experiments/run_microservices.py --config configs/orders.json --out results/ms
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import JsonlWriter, make_dpa

from aisqa.agents.prioritizer import RLPrioritizer
from aisqa.agents.tga import TestGenerationAgent
from aisqa.llm import make_llm
from aisqa.loop import make_config, make_coordinator, run_cycle
from aisqa.runners.maven import MavenReplayRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--configs", nargs="+", default=["B1", "B3", "B4", "FULL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--dpa", choices=["code", "metric"], default="code")
    ap.add_argument("--workdir", default="/tmp/aisqa_ms")
    ap.add_argument("--out", default="results/ms")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    write = JsonlWriter(out / f"{cfg['system']}.jsonl")
    interval, horizon = cfg["ci_interval_hours"], cfg["release_horizon_hours"]
    n_cycles = int(horizon // interval)
    decisions_csv = out / f"{cfg['system']}_decisions_for_review.csv"

    for seed in args.seeds:
        dpa = make_dpa(args.dpa, online=True, seed=seed) if "FULL" in args.configs else None
        prio, clock = RLPrioritizer(seed=seed), 0
        coords = {k: make_coordinator(make_config(k), seed) for k in args.configs if k not in ("B1", "B4")}
        warm = cfg.get("warmup_defects", [])
        if dpa is not None and warm:
            wm, wl = [], []
            for d in warm:
                r = MavenReplayRunner(cfg, d, args.workdir)
                wm += r.methods(); wl += [int(m.id in r.ground_truth()) for m in r.methods()]
                r.cleanup()
            dpa.fit(wm, wl)

        for d in cfg["defects"]:
            runner = MavenReplayRunner(cfg, d, args.workdir)
            for key in args.configs:
                rec = {"system": cfg["system"], "defect": d["id"], "seed": seed, "config": key}
                if key == "B1":
                    det = runner.existing_suite_detects()
                    rec.update(detected=det, ttd_hours=interval if det else horizon)
                elif key == "B4":
                    vb, vf = runner.suite_verdicts("buggy"), runner.suite_verdicts("fixed")
                    revealing = {t for t, (fb, _) in vb.items() if fb and not vf.get(t, (True, 0))[0]}
                    det, ttd = False, horizon
                    for cyc in range(n_cycles):
                        chosen = prio.select({t: dur for t, (_, dur) in vb.items()}, args.budget, clock)
                        prio.update({t: vb[t][0] for t in chosen}, clock)
                        clock += 1
                        if revealing & set(chosen):
                            det, ttd = True, (cyc + 1) * interval
                            break
                    rec.update(detected=det, ttd_hours=ttd, cycles_used=cyc + 1)
                else:
                    c = make_config(key, budget=args.budget)
                    det, ttd = False, horizon
                    for cyc in range(n_cycles):
                        tga = TestGenerationAgent(make_llm(seed=seed), use_feedback=c.exec_feedback)
                        res = run_cycle(runner, c, tga, dpa if c.use_dpa else None, coords[key])
                        if key == "FULL":
                            with open(decisions_csv, "a", newline="") as f:
                                w = csv.writer(f)
                                for dec in res.decisions:
                                    w.writerow([cfg["system"], d["id"], seed, cyc, dec["test_id"],
                                                dec["situation"], dec["action"], dec["rationale"], "", ""])
                        if res.defect_detected:
                            det = True
                            ttd = (cyc + res.detection_step / c.budget) * interval
                            break
                    rec.update(detected=det, ttd_hours=ttd, cycles_used=cyc + 1)
                write(rec)
                print(rec, flush=True)
            runner.cleanup()


if __name__ == "__main__":
    main()
