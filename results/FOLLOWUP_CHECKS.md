# Follow-up checks: Lang-4 coverage rerun and scheduled-label experiment

Code: patch 0008 (commit 908ed5c), `code_hash` 610c838d6693e75b. These records must not be pooled with
`results/d4j_matched` (5cbbb0c81c5ccd0c). The controlled rerun with a static-allocation arm was **not** run.
Model: qwen2.5-coder:7b-ctx16k (local Ollama). Summaries are produced by
`scripts/summarize_lang4_check.py` and `scripts/summarize_scheduled.py` from the raw files below.

## 1. Lang-4 coverage rerun (`results/d4j_lang4_check`)

Run: 2026-12-09 19:06 to 20:55 (1 h 49 min), arms A1, A2, FULL, seeds 0-4, `--matched-warmup --eval-bugs 4`, fail=0.
Raw: `Lang.jsonl` (RQ2 records with `coverage_receipts`), `risk_scores.jsonl`, policies, `run.log` per seed.
Coverage is in percent. "Archived" is the value in `results/d4j_matched`.

| Arm | Seed | Coverage % (new) | Archived % | Receipts | fresh_report | missing_report | Lines from fresh reports | Lines from other receipts | pass/fail/invalid/flaky | rc of missing |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 Without online update | 0 | 0.00 | 95.65 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| A1 Without online update | 1 | 91.30 | 95.65 | 1 | 1 | 0 | 23 | 0 | 0/1/29/0 | - |
| A1 Without online update | 2 | 91.30 | 0.00 | 1 | 1 | 0 | 23 | 0 | 0/1/29/0 | - |
| A1 Without online update | 3 | 91.30 | 95.65 | 1 | 1 | 0 | 23 | 0 | 0/1/29/0 | - |
| A1 Without online update | 4 | 91.30 | 95.65 | 1 | 1 | 0 | 23 | 0 | 0/1/29/0 | - |
| A2 Without execution feedback | 0 | 0.00 | 0.00 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| A2 Without execution feedback | 1 | 0.00 | 0.00 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| A2 Without execution feedback | 2 | 0.00 | 0.00 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| A2 Without execution feedback | 3 | 0.00 | 0.00 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| A2 Without execution feedback | 4 | 0.00 | 0.00 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| AISQA-Loop | 0 | 0.00 | 95.65 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |
| AISQA-Loop | 1 | 91.30 | 91.30 | 1 | 1 | 0 | 23 | 0 | 0/1/29/0 | - |
| AISQA-Loop | 2 | 91.30 | 0.00 | 1 | 1 | 0 | 23 | 0 | 0/1/29/0 | - |
| AISQA-Loop | 3 | 95.65 | 95.65 | 6 | 6 | 0 | 142 | 0 | 0/6/24/0 | - |
| AISQA-Loop | 4 | 0.00 | 95.65 | 0 | 0 | 0 | 0 | 0 | 0/0/30/0 | - |

records: 15; code_hash: ['610c838d6693e75b']
receipts total: 12; by status: {'fresh_report': 12}
missing_report rate: 0/12 = 0.0%
every counted line from a fresh report: True

Reading:
- All 12 receipts are `fresh_report`; none is `missing_report`. Every counted line comes from a fresh report.
- Whenever an arm had a failing test (FULL seeds 1, 2, 3), coverage was 91.30, 91.30 and 95.65, within the archived range.
  The 0% cells are runs where all 30 tests were invalid, so no coverage call took place; they are not collector failures.
- The new run does not reproduce the archive cell by cell (e.g. A1 seed 0 and FULL seed 4: 0 now, 95.65 archived;
  A1 and FULL seed 2: 91.30 now, 0 archived). Which tests are valid depends on LLM sampling, which is not deterministic.
  A2 matches the archive exactly (all invalid).
- Collector failure rate: 0 of 12 calls. Twelve calls on one bug is too few to bound the rate; it needs more bugs.

## 2. Scheduled-label experiment (`results/d4j_scheduled`)

Run: 2026-12-09 20:56 to 21:56 (about 1 h), no LLM, Lang bugs 1-40, warm-up 10, seeds 0-4, 27 evaluated bugs per seed;
the 23 bugs with both classes present contribute AUC, AP and recall@5. Raw: `scheduled.jsonl` (405 records), `run.log`.
Arms: frozen (never updated); pos_only (updated with the bug's defective methods after each bug); full (updated with
all method labels after each bug). Each bug is scored before its own labels are used.

records: 405; seeds: [0, 1, 2, 3, 4]; two-class bugs: 23 [30, 29, 27, 26, 24, 22, 21, 20, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 3, 1]
two-class records per seed/arm: {(0, 'frozen'): 23, (0, 'full'): 23, (0, 'pos_only'): 23, (1, 'frozen'): 23, (1, 'full'): 23, (1, 'pos_only'): 23, (2, 'frozen'): 23, (2, 'full'): 23, (2, 'pos_only'): 23, (3, 'frozen'): 23, (3, 'full'): 23, (3, 'pos_only'): 23, (4, 'frozen'): 23, (4, 'full'): 23, (4, 'pos_only'): 23}

| Seed | Arm | n bugs | Mean AUC | Mean AP | Mean recall@5 |
|---|---|---|---|---|---|
| 0 | frozen | 23 | 0.7648 | 0.4120 | 0.6087 |
| 0 | pos_only | 23 | 0.7635 | 0.4091 | 0.6087 |
| 0 | full | 23 | 0.7766 | 0.4796 | 0.6087 |
| 1 | frozen | 23 | 0.6041 | 0.2887 | 0.5217 |
| 1 | pos_only | 23 | 0.6460 | 0.3666 | 0.5217 |
| 1 | full | 23 | 0.7093 | 0.3785 | 0.4783 |
| 2 | frozen | 23 | 0.8137 | 0.5671 | 0.6087 |
| 2 | pos_only | 23 | 0.8318 | 0.5652 | 0.6087 |
| 2 | full | 23 | 0.8293 | 0.5078 | 0.6087 |
| 3 | frozen | 23 | 0.3889 | 0.1203 | 0.1522 |
| 3 | pos_only | 23 | 0.4225 | 0.1891 | 0.3913 |
| 3 | full | 23 | 0.6876 | 0.3795 | 0.4565 |
| 4 | frozen | 23 | 0.6844 | 0.1765 | 0.4783 |
| 4 | pos_only | 23 | 0.6989 | 0.3426 | 0.4565 |
| 4 | full | 23 | 0.7465 | 0.3217 | 0.5217 |
| all | frozen | 23 | 0.6512 | 0.3129 | 0.4739 |
| all | pos_only | 23 | 0.6725 | 0.3745 | 0.5174 |
| all | full | 23 | 0.7499 | 0.4134 | 0.5348 |

pos_only - frozen: auc mean +0.0214 (up 43, down 20, n 115); ap mean +0.0616 (up 46, down 18, n 115); recall_at_5 mean +0.0435 (up 7, down 2, n 115)
full - frozen: auc mean +0.0987 (up 65, down 20, n 115); ap mean +0.1005 (up 65, down 20, n 115); recall_at_5 mean +0.0609 (up 12, down 5, n 115)

Reading:
- With verified labels after every bug, the full-label arm has higher mean AUC (0.750 vs 0.651 frozen), AP and recall@5;
  pos_only is smaller (AUC +0.021). The gain is not uniform: full vs frozen AUC is up in 65 and down in 20 of 115 bug-seed pairs;
  seed 2 has no AUC gain for full and seed 0 almost none.
- No significance test was run. Pairs share seeds and bugs, so they are dependent.
- **Frozen arm vs the matched run.** The frozen mean AUC here is 0.651, while B5 in `results/d4j_matched` is 0.483 (same 23 bugs).
  Per seed (scheduled / matched B5): seed 0 0.765 / 0.768, seed 1 0.604 / 0.227, seed 2 0.814 / 0.195, seed 3 0.389 / 0.523,
  seed 4 0.684 / 0.704. The script is not bit-identical to the matched run (it consumes random numbers in a different order),
  so the frozen DPA is a different fit. Seeds 0 and 4 agree closely; seeds 1, 2 and 3 do not. This suggests the ranking
  quality of the warm-up DPA depends strongly on training randomness; I did not investigate the cause. Compare arms
  within this experiment, not against the matched numbers.
- The experiment shows what the update can do when labels are delivered; it does not show how often the loop delivers them.

## Files
Kept: `results/d4j_lang4_check/**` (except `checkpoint.pkl`), `results/d4j_scheduled/*`, this file, the two summary scripts.
Left out of git: `results/d4j_lang4_check/seed*/checkpoint.pkl` (5 x 4.7 MB, resume state only; `.gitignore` now covers
`results/*/seed*/checkpoint.pkl`). No file exceeds 50 MB.
