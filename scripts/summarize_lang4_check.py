"""Summarize results/d4j_lang4_check (reviewer C1) against the archived Lang-4 values in results/d4j_matched."""
import collections, glob, json, sys

root = sys.argv[1]
ARCH = {}
for l in open(f"{root}/results/d4j_matched/Lang.jsonl"):
    r = json.loads(l)
    if r.get("rq") == "RQ2" and r["bug"] == 4:
        ARCH[(r["config"], r["seed"])] = r["coverage"]

recs = []
for f in sorted(glob.glob(f"{root}/results/d4j_lang4_check/seed*/Lang.jsonl")):
    recs += [json.loads(l) for l in open(f) if '"RQ2"' in l]
recs = [r for r in recs if r.get("rq") == "RQ2"]

rows, tot = [], collections.Counter()
hashes = set()
for r in sorted(recs, key=lambda r: (r["config"], r["seed"])):
    rc = r.get("coverage_receipts", [])
    st = collections.Counter(x.get("status", "?") for x in rc)
    tot.update(st)
    hashes.add(r.get("code_hash"))
    fresh_lines = sum(x["lines"] for x in rc if x.get("status") == "fresh_report")
    stale_lines = sum(x["lines"] for x in rc if x.get("status") != "fresh_report")
    oc = collections.Counter(r["outcomes"])
    rows.append((r["config"], r["seed"], r["coverage"], ARCH.get((r["config"], r["seed"])),
                 len(rc), st["fresh_report"], st["missing_report"], fresh_lines, stale_lines,
                 oc["passing"], oc["failing"], oc["invalid"], oc["flaky"],
                 sorted({x["rc"] for x in rc if x.get("status") == "missing_report"})))

print("| Arm | Seed | Coverage % (new) | Archived % | Receipts | fresh_report | missing_report | "
      "Lines from fresh reports | Lines from other receipts | pass/fail/invalid/flaky | rc of missing |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for c, s, cov, a, n, fr, mi, fl, sl, p, fa, inv, fk, rcs in rows:
    a = "-" if a is None else f"{a:.2f}"
    print(f"| {c} | {s} | {cov:.2f} | {a} | {n} | {fr} | {mi} | {fl} | {sl} | {p}/{fa}/{inv}/{fk} | {rcs or '-'} |")
print()
print(f"records: {len(recs)}; code_hash: {sorted(map(str, hashes))}")
print(f"receipts total: {sum(tot.values())}; by status: {dict(tot)}")
n_all = sum(tot.values())
if n_all:
    print(f"missing_report rate: {tot['missing_report']}/{n_all} = {100 * tot['missing_report'] / n_all:.1f}%")
print("every counted line from a fresh report:", all(r[8] == 0 for r in rows))
