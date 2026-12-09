# Run kit: experiments the reviewer report asks for (C1, M1, M3)

These runs need Defects4J, Docker, and the local Ollama model, so they must run on the author's machine. Manuscript v7 does not depend on them: it reports the archived evidence and lists these runs as required before any effectiveness claim.

## 0. Apply the patch on a new branch (do not change the archived run)

```
cd <repo>
git checkout -b revision-reviewer-c1
git apply 0008-coverage-receipts-FS-arm-scheduled-labels.diff
python -m pytest -q tests/test_core.py
git add -A && git commit -m "Coverage receipts, FULL-static arm, scheduled-label experiment (reviewer C1, M1, M3)"
```

The patch changes `aisqa/` and `experiments/`, so new records carry a new `code_hash`. Never pool them with `results/d4j_matched`.

What the patch does:
- `aisqa/runners/defects4j.py`: deletes `coverage.xml` before every coverage call, checks the return code, and stores a receipt per call (`test`, `target`, `rc`, `report`, `lines`, `status` = `fresh_report` or `missing_report`). A missing report is never read as coverage.
- `experiments/run_defects4j.py`: clears the report and the receipts before every arm, writes `coverage_receipts` into each RQ2 record, adds `--eval-bugs` (diagnostics on selected bugs), and treats `FS` as an online arm.
- `aisqa/loop.py`, `aisqa/agents/coordinator.py`: preset `FS` = FULL-static allocator (same DPA, online update, feedback, and repair as FULL; fixed explore/repair schedule; RETRAIN as soon as a label is pending).
- `experiments/scheduled_label_update.py`: frozen vs. positive-label updates vs. full-label updates on a fixed schedule, no LLM.

## 1. Lang-4 coverage diagnostic (C1, about 1-2 hours)

```
OUT=results/d4j_lang4_check CONFIGS="A1 A2 FULL" SEEDS="0 1 2 3 4" PARALLEL=3 \
EXTRA="--matched-warmup --save-scores --eval-bugs 4" scripts/run_d4j_docker.sh
```

Readout: for each arm and seed, the coverage and the receipts. If every counted line comes from a `fresh_report` and FULL still reaches about 91-96% in the seeds where it has passing or failing tests, the archived Lang-4 value is confirmed. Count `missing_report` receipts across all cycles: this is the collector failure rate the archive cannot show.

## 2. Scheduled-label experiment (M3, no LLM, about 3-6 hours on CPU)

```
docker run --rm -v "$PWD":/work:ro -v "$PWD/results":/out -e TORCH_NUM_THREADS=3 aisqa-d4j-torch \
  bash -c "cd /work && python experiments/scheduled_label_update.py --project Lang --bugs 1-40 --warmup 10 \
           --seeds 0 1 2 3 4 --out /out/d4j_scheduled"
```

Readout: AUC, average precision, and recall@5 of `frozen`, `pos_only`, and `full` per bug and seed. This shows what the update can do when verified labels arrive after every bug, separately from how often the loop delivers them.

## 3. Controlled rerun (M1; only if the paper keeps an effectiveness claim; about 8-10 days)

```
OUT=results/d4j_v2 CONFIGS="B2 B3 A1 A2 FS FULL" SEEDS="0 1 2 3 4" PARALLEL=3 \
EXTRA="--matched-warmup --save-scores" scripts/run_d4j_docker.sh
```

All six arms then share one implementation, one model digest, one timeout rule, and one warm-up DPA per seed. FULL vs FS isolates the PPO allocator. Before starting, commit a dated plan naming the primary estimand (for example, FULL minus FS mean coverage over bugs), the comparison family, and the seeds.

## Prompt for Claude Code (VS Code, repository open)

```
Apply 0008-coverage-receipts-FS-arm-scheduled-labels.diff on a new branch revision-reviewer-c1 and commit it.
Do not modify results/d4j, results/d4j_matched, or results/d4j_combined. Then:
1. Run the Lang-4 diagnostic (RUN_KIT step 1). When it finishes, report per arm and seed: coverage,
   number of receipts by status, and whether every counted line came from a fresh report. Compare with the
   archived values (A1 95.65 in seeds 0, 1, 3, 4; FULL 95.65/91.30/0/95.65/95.65 for seeds 0-4; A2 0).
2. Run the scheduled-label experiment (RUN_KIT step 2) and summarize mean AUC, AP, and recall@5 per arm
   over the 23 two-class bugs, per seed and overall.
3. Do not start step 3 without asking me.
Write the summaries to results/REVIEWER_CHECKS.md and show me the git diff before committing results.
```
