#!/usr/bin/env bash
# Reproduce every number of the manuscript that comes from archived files (no Defects4J, no LLM).
# Requires: python3 with numpy, scipy, pandas, scikit-learn.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-reproduced}"; mkdir -p "$OUT"
echo "== Tables 5 and 9 (prediction, generation) and paired tests"
python3 experiments/analyze_d4j.py --results results/d4j_combined --out "$OUT/d4j"
diff -q "$OUT/d4j/tables_d4j.tex" results/d4j_matched_analysis/tables_d4j.tex && echo "tables identical to the archive"
echo "== Table 4 (NASA, metric-only MLP): means and SDs over the archived folds"
python3 - <<'PY'
import pandas as pd
for d in ["JM1", "KC1", "PC1"]:
    f = pd.read_csv(f"results/rq1/folds_{d}.csv")
    print(d); print(f.groupby("model")[["accuracy", "recall", "fpr", "mcc", "auc"]].agg(["mean", "std"]).round(3).to_string())
PY
echo "== Exposure, top-k changes, coverage provenance, per-seed and leave-one-bug-out estimates"
python3 scripts/audit_archive.py --out "$OUT/audit" > /dev/null && echo "written $OUT/audit/audit_summary.json"
echo "== Table 6 (ranking quality; uses results/labels/lang_label_manifest.json)"
python3 scripts/ranking_audit.py > "$OUT/ranking.json" && cat "$OUT/ranking.json"
echo "== Follow-up: refit variability, scheduled-label experiment, Lang-4 receipts (Sections 4.2, 4.4, 4.5)"
python3 scripts/followup_audit.py --out "$OUT/followup_summary.json" > /dev/null && echo "written $OUT/followup_summary.json"
python3 scripts/summarize_lang4_check.py . > "$OUT/lang4_check.txt" 2>&1 || true
python3 scripts/summarize_scheduled.py results/d4j_scheduled/scheduled.jsonl > "$OUT/scheduled.txt" 2>&1 || true
echo "== Label-rule sensitivity (Table 7: strict label rules S1 and S2; FPR denominators for the Table 5 note)"
python3 scripts/label_sensitivity.py --out "$OUT/label_sensitivity.json" > "$OUT/label_sensitivity.txt" && cat "$OUT/label_sensitivity.txt" | head -20
echo "== NASA sensitivity with a clean inner split (about 4 minutes; set SKIP_NASA=1 to skip)"
if [[ -z "${SKIP_NASA:-}" ]]; then python3 scripts/nasa_clean_inner_split.py --out "$OUT/nasa_clean.csv"; fi
