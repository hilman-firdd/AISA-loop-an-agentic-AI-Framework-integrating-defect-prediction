"""Scheduled-label experiment (reviewer report M3): what can the online update do when labels do arrive?

For each seed, one DPA is fitted on the warm-up bugs and cloned three times:
  frozen      never updated (the B5/A1 reference),
  pos_only    after each evaluated bug, updated with that bug's verified defective methods as positives
              (the label type the loop produces, but delivered on schedule for every bug),
  full        after each evaluated bug, updated with all of that bug's method labels (positives and negatives).
Each bug is scored before its own labels are used (prequential). No LLM and no test generation are needed;
only Defects4J checkouts and the code DPA.

Usage (inside the aisqa-d4j container, like run_defects4j.py):
  python experiments/scheduled_label_update.py --project Lang --bugs 1-40 --warmup 10 \
      --seeds 0 1 2 3 4 --out results/d4j_scheduled
Output: <out>/scheduled.jsonl with per bug, seed and arm: AUC, average precision, recall@5, accuracy,
recall, FPR, MCC, and the label count fed after the bug.
"""
import argparse, json, random, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import clone_dpa, make_dpa                   # noqa: E402  (puts the repo root on sys.path)
from aisqa.metrics import classification_metrics          # noqa: E402
from aisqa.runners.defects4j import Defects4JRunner       # noqa: E402


def parse_bugs(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--bugs", default="1-40")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workdir", default="/tmp/aisqa_d4j")
    ap.add_argument("--out", default="results/d4j_scheduled")
    ap.add_argument("--deprecated", default="2,18,25")
    a = ap.parse_args()
    dep = {int(x) for x in a.deprecated.split(",") if x}
    bugs = sorted([b for b in parse_bugs(a.bugs) if b not in dep], reverse=True)
    warm, evalb = bugs[: a.warmup], bugs[a.warmup:]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "scheduled.jsonl", "a")
    for seed in a.seeds:
        random.seed(seed); np.random.seed(seed)
        base = make_dpa("code", online=True, seed=seed)
        wm, wl = [], []
        for b in warm:
            r = Defects4JRunner(a.project, b, a.workdir); t = r.ground_truth()
            wm += r.methods(); wl += [int(m.id in t) for m in r.methods()]; r.cleanup()
        base.fit(wm, wl)
        arms = {"frozen": clone_dpa(base, online=False), "pos_only": clone_dpa(base, online=True),
                "full": clone_dpa(base, online=True)}
        for b in evalb:
            r = Defects4JRunner(a.project, b, a.workdir); truth = r.ground_truth(); ms = r.methods()
            y = np.array([m.id in truth for m in ms])
            for name, dpa in arms.items():
                risk = dpa.score(ms); p = np.array([risk[m.id] for m in ms])
                rec = {"bug": b, "seed": seed, "arm": name, **classification_metrics(y.astype(int), (p >= 0.5).astype(int), p)}
                if 0 < y.sum() < len(y):
                    rec["auc"] = float(roc_auc_score(y, p)); rec["ap"] = float(average_precision_score(y, p))
                    top = [m.id for m, _ in sorted(zip(ms, p), key=lambda kv: (-round(kv[1], 6), kv[0].id))][:5]
                    rec["recall_at_5"] = sum(t in truth for t in top) / y.sum()
                if name == "pos_only":
                    pos = [m for m in ms if m.id in truth]; dpa.update(pos, [1] * len(pos)); rec["labels_fed"] = len(pos)
                elif name == "full":
                    dpa.update(ms, [int(m.id in truth) for m in ms]); rec["labels_fed"] = len(ms)
                fh.write(json.dumps(rec) + "\n"); fh.flush()
            r.cleanup()
            print(f"seed={seed} bug={b} done", flush=True)


if __name__ == "__main__":
    main()
