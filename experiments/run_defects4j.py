"""RQ1b + RQ2 on Defects4J (prequential, chronological order).

For each project, bugs are processed from oldest to newest (in Defects4J the
highest bug id is the oldest). The first `--warmup` bugs only train the DPA.
For every later bug and every configuration:
  1. the DPA scores the candidate methods  -> prediction metrics (RQ1b)
  2. the loop runs one CI cycle with budget B -> validity, coverage, detection (RQ2)
  3. confirmed labels update the DPA online (FULL, A2); A1/B5 stay offline.

Example:
  export AISQA_LLM_PROVIDER=openai AISQA_LLM_MODEL=gpt-4o-2024-08-06 OPENAI_API_KEY=...
  python experiments/run_defects4j.py --project Lang --bugs 1-40 --warmup 10 \
      --configs B2 B3 A1 A2 FULL --seeds 0 1 2 3 4 --dpa code --out results/d4j
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import code_hash, clone_dpa, JsonlWriter, make_dpa, prediction_metrics  # (puts the repo root on sys.path)

import checkpoint

from aisqa.agents.tga import TestGenerationAgent
from aisqa.llm import make_llm
from aisqa.loop import make_config, make_coordinator, run_cycle
from aisqa.runners.defects4j import Defects4JRunner


def parse_bugs(spec: str, order: str = "desc") -> list[int]:
    """Return bug ids oldest first.

    Defects4J ids are assumed to be in reverse chronological order (higher id =
    older). Verify for your projects with `defects4j info -p P -b N` and pass
    --order asc if the opposite holds.
    """
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(set(out), reverse=(order == "desc"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--bugs", required=True, help="e.g. 1-40 or 1,3,5-9")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--order", choices=["desc", "asc"], default="desc")
    ap.add_argument("--configs", nargs="+", default=["B2", "B3", "A1", "A2", "FULL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--dpa", choices=["code", "metric"], default="code")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workdir", default="/tmp/aisqa_d4j")
    ap.add_argument("--out", default="results/d4j")
    ap.add_argument("--keep-checkouts", action="store_true")
    ap.add_argument("--eval-bugs", default="", help="comma list: evaluate only these bugs after the warm-up (diagnostics)")
    ap.add_argument("--matched-warmup", action="store_true",
                    help="fit ONE DPA per seed on the warm-up bugs and give every arm (B5, A1, A2, FULL) an "
                         "independent copy, so arms start from the same model state (default: each arm "
                         "fits its own DPA, as in the archived 2026-11/12 runs)")
    ap.add_argument("--save-scores", action="store_true",
                    help="write method-level risk scores before each cycle to risk_scores.jsonl")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/checkpoint.pkl (bug-level; see checkpoint.py)")
    args = ap.parse_args()

    out = Path(args.out)
    jsonl = out / f"{args.project}.jsonl"
    ck_path = out / "checkpoint.pkl"
    ck = checkpoint.load(ck_path) if args.resume else None
    if ck is not None:          # drop records of a bug that was interrupted half-way
        checkpoint.truncate(jsonl, ck["jsonl_bytes"])
        print(f"resuming seed={ck['seed']} at eval bug #{ck['next_bug']} config #{ck['next_cfg']}",
              flush=True)
    write = JsonlWriter(jsonl)
    chash = code_hash()
    write_scores = JsonlWriter(out / "risk_scores.jsonl") if args.save_scores else None
    bugs = parse_bugs(args.bugs, args.order)
    warm, evalb = bugs[: args.warmup], bugs[args.warmup:]
    if args.eval_bugs:
        keep = {int(x) for x in args.eval_bugs.split(",")}
        evalb = [b for b in evalb if b in keep]

    for si, seed in enumerate(args.seeds):
        if ck is not None and si < args.seeds.index(ck["seed"]):
            continue            # seed already completed before the checkpoint
        if ck is not None and seed == ck["seed"]:
            dpas, coords = checkpoint.restore(ck)
            start, start_cfg = ck["next_bug"], ck["next_cfg"]
        else:
            # one DPA per configuration that uses it; B5 = offline copy of the DPA
            keys = [k for k in args.configs + ["B5"] if k not in ("B2", "B3")]
            if args.matched_warmup:
                base = make_dpa(args.dpa, online=True, seed=seed)
            else:
                dpas = {k: make_dpa(args.dpa, online=(k in ("FULL", "A2", "FS")), seed=seed) for k in keys}
            coords = {k: make_coordinator(make_config(k), seed) for k in args.configs}
            wm, wl = [], []
            for b in warm:
                r = Defects4JRunner(args.project, b, args.workdir)
                truth = r.ground_truth()
                wm += r.methods()
                wl += [int(m.id in truth) for m in r.methods()]
                if not args.keep_checkouts:
                    r.cleanup()
            if args.matched_warmup:
                base.fit(wm, wl)
                dpas = {k: clone_dpa(base, online=(k in ("FULL", "A2", "FS"))) for k in keys}
            else:
                for d in dpas.values():
                    d.fit(wm, wl)
            start, start_cfg = 0, 0
            checkpoint.save(ck_path, seed=seed, next_bug=0, next_cfg=0, jsonl=jsonl, dpas=dpas,
                            coords=coords)

        for bi, b in enumerate(evalb):
            if bi < start:
                continue
            first_cfg = start_cfg if bi == start else 0
            runner = Defects4JRunner(args.project, b, args.workdir)
            truth = runner.ground_truth()
            # B5 offline DPA: prediction only
            if first_cfg == 0:      # (already written if resuming inside this bug)
                b5 = dpas["B5"].score(runner.methods())
                if write_scores is not None:
                    write_scores({"bug": b, "seed": seed, "config": "B5 Offline DPA", "risk": b5})
                write({"rq": "RQ1b", "project": args.project, "bug": b, "seed": seed,
                       "config": "B5 Offline DPA", "code_hash": chash, **prediction_metrics(b5, truth)})
            for ci, key in enumerate(args.configs):
                if ci < first_cfg:
                    continue
                cfg = make_config(key, budget=args.budget)
                llm = make_llm(temperature=args.temperature, seed=seed)
                tga = TestGenerationAgent(llm, use_feedback=cfg.exec_feedback)
                if hasattr(runner, "reset_receipts"):
                    runner.reset_receipts()               # patch 0008: no report survives into the next arm
                res = run_cycle(runner, cfg, tga, dpas.get(key), coords[key])
                rec = {"rq": "RQ2", "project": args.project, "bug": b, "seed": seed,
                       **res.to_dict(), "llm_model": llm.model, "llm_usage": llm.usage(),
                       "code_hash": chash, "matched_warmup": bool(args.matched_warmup),
                       "coverage_receipts": list(getattr(runner, "coverage_receipts", []))}
                if write_scores is not None:
                    write_scores({"bug": b, "seed": seed, "config": cfg.name, "risk": res.risk_before})
                rec.pop("risk_before")
                write(rec)
                if cfg.use_dpa:
                    write({"rq": "RQ1b", "project": args.project, "bug": b, "seed": seed,
                           "config": cfg.name, "code_hash": chash, **prediction_metrics(res.risk_before, truth)})
                print(f"seed={seed} bug={b} {cfg.name}: tests={res.n_tests} "
                      f"valid={res.valid_ratio:.1f}% cov={res.coverage:.1f}% "
                      f"detected={res.defect_detected}", flush=True)
                checkpoint.save(ck_path, seed=seed, next_bug=bi, next_cfg=ci + 1, jsonl=jsonl,
                                dpas=dpas, coords=coords)
            if not args.keep_checkouts:
                runner.cleanup()
            checkpoint.save(ck_path, seed=seed, next_bug=bi + 1, next_cfg=0, jsonl=jsonl, dpas=dpas,
                            coords=coords)
        for k, c in coords.items():
            if hasattr(c, "save"):
                c.save(out / f"policy_{args.project}_{k}_seed{seed}.json")


if __name__ == "__main__":
    main()
