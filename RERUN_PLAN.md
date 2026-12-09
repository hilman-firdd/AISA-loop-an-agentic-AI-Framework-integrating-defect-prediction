# Controlled re-run plan (from the pre-submission audit of 2026-12-05)

The archived Lang runs (`results/d4j`, snapshot c12feeb) are kept as the **exploratory** study.
Control found in them: A1 and B5 are the *same* offline DPA fitted separately, yet their AUC differs
by 0.173 (17 bugs up, 6 down, raw p = 0.0005; `experiments/analyze_d4j.py`, `control_A1_vs_B5`).
Warm-start variation alone is therefore as large as any between-arm prediction difference, so the
effect of the online update cannot be read from those runs.

## What is implemented now (flags, default off, so archived runs stay reproducible)
| Need (audit) | Implementation |
|---|---|
| Same starting model for every arm (finding 2) | `run_defects4j.py --matched-warmup`: one DPA fitted per seed, `clone_dpa()` gives B5/A1/A2/FULL independent copies (weights, vocabulary, replay buffer). Unit test: `test_matched_warmup_clones_are_identical_and_independent`. **Selesai; dipakai di `results/d4j_matched`.** |
| Method-level scores kept (findings 2, 4) | `--save-scores` -> `risk_scores.jsonl` (bug, seed, config, risk per method). **Selesai; dipakai di `results/d4j_matched`.** |
| Map cycles to code (finding 5) | every record carries `code_hash` (hash of `aisqa/` + `experiments/*.py`) and `matched_warmup`. Freeze the code before the run; refuse to pool records with different hashes. **Selesai; dipakai di `results/d4j_matched`.** |
| One script for the tables (finding 9) | `experiments/analyze_d4j.py` (also called by `make_tables.py`): bug-level pairing, Holm over the reference arms, raw + adjusted p, win/loss/tie, marginal A12, H2 sensitivity, exposure counts. **Selesai; dipakai di `results/d4j_matched`.** |
| NASA dependence (finding 7) | `experiments/nasa_corrected_t.py` (corrected resampled t, Holm per dataset); `make_tables.py` no longer prints significance markers. |

## Still to do before any causal claim
1. **Freeze code, then run** `scripts/run_d4j_docker.sh` with `--matched-warmup --save-scores`; do not apply patches mid-run. Check that all `code_hash` values are equal. **Selesai:** `results/d4j_matched` (6–9 Des 2026), satu `code_hash` 5cbbb0c81c5ccd0c di 945 record.
2. **Allocator contrast (finding 3):** add a preset `FULL-static`: same DPA, online updates, repair rules and budget as FULL, but a fixed explore/repair schedule instead of PPO. B3 differs from FULL in more than the allocator. *Belum dikerjakan.*
3. **Feedback channels (finding 3):** split A2 into prompt feedback (new tests) and repair feedback (error messages to repair prompts), one row each. *Belum dikerjakan.*
4. **Update events (finding 4):** log, per cycle, eligible retrain steps, labelled methods, performed updates and the change of the risk scores (needs a step-log callback in `run_cycle`; the driver currently does not pass one). *Belum dikerjakan.*
5. **Label audit (finding 4):** compare the test-target proxy label with the patch-based method label offline. *Belum dikerjakan.*
6. **Prospective candidates (finding 1):** build the candidate set from the buggy snapshot or the change under test (e.g. files changed in the commit range since the previous bug) instead of `classes.modified`; keep fix metadata in the evaluator only. Publish the selection rule, the 400-method cap and truncation counts. *Belum dikerjakan.*
7. **Coverage freshness (finding 8):** check the exit status of the coverage command and delete `coverage.xml` before each attempt. *Belum dikerjakan.*
8. **Bug order (finding 1):** record introduction dates per bug if the paper speaks of chronology; the driver only sorts bug ids. *Belum dikerjakan.*
9. **Power:** add a second and third Defects4J project (Chart, Math, Time) and, if possible, a larger model or an equal-token comparison; report tokens next to calls. *Belum dikerjakan.*
10. **Dated protocol:** archive H1/H2 with margins and the analysis plan (commit or registered plan) *before* the run. *Belum dikerjakan.*
