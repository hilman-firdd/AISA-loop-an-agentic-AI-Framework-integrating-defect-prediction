"""Rebuild the per-method evaluation labels of the Defects4J Lang replay (reviewer report M4, M9).

fixed = revision.id.fixed of commons-lang; buggy = fixed + <id>.src.patch (Defects4J patches map fixed -> buggy).
A method is defective when its span widened by one line contains a line the fix deletes or modifies, or the point
where it inserts code (the rule of aisqa/runners/defects4j.py). Also records the label provenance and method size.
Needs:  git clone --filter=blob:none https://github.com/rjust/defects4j  (checkout v3.0.1)
        git clone --filter=blob:none --no-checkout https://github.com/apache/commons-lang
Usage:  python scripts/rebuild_labels.py --d4j <defects4j> --lang <commons-lang> --out results/labels/lang_label_manifest.json
"""
import argparse, csv, json, os, subprocess, sys, tempfile, difflib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aisqa.runners.java_utils import extract_methods
ap = argparse.ArgumentParser(); ap.add_argument("--d4j", required=True); ap.add_argument("--lang", required=True)
ap.add_argument("--out", default="results/labels/lang_label_manifest.json"); args = ap.parse_args()
D4J = os.path.join(args.d4j, "framework/projects/Lang"); LANG = args.lang
bugs = {int(r["bug.id"]): r for r in csv.DictReader(open(f"{D4J}/active-bugs.csv"))}
layout = {l.split(",")[0]: l.strip().split(",")[1] for l in open(f"{D4J}/dir-layout.csv")}
def show(rev, path): return subprocess.run(["git","-C",LANG,"show",f"{rev}:{path}"],capture_output=True,text=True).stdout
out = {}
for bid in range(1, 41):
    if bid not in bugs: continue
    r = bugs[bid]; fx, bg = r["revision.id.fixed"], r["revision.id.buggy"]
    src_dir = layout.get(bg) or layout.get(fx)
    classes = [c.strip() for c in open(f"{D4J}/modified_classes/{bid}.src") if c.strip()]
    with tempfile.TemporaryDirectory() as td:
        files = {}
        for c in classes:
            rel = c.split("$")[0].replace(".", "/") + ".java"; p = os.path.join(td, src_dir, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(show(fx, f"{src_dir}/{rel}")); files[c] = (p, rel)
        fixed_txt = {c: open(p).read() for c, (p, rel) in files.items()}
        subprocess.run(["patch","-p1","-s","-d",td,"-i",f"{D4J}/patches/{bid}.src.patch"],check=True)
        methods, size, prov = [], {}, {}
        for c in classes:
            p, rel = files[c]; bsrc = open(p).read()
            a, b = bsrc.splitlines(), fixed_txt[c].splitlines()
            direct, ins = set(), set()
            for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag in ("replace", "delete"): direct.update(range(i1 + 1, i2 + 1))
                elif tag == "insert": ins.add(max(1, i1))
            for m in extract_methods(bsrc, c, rel):
                methods.append(m.id); size[m.id] = len(m.lines)
                lo, hi = min(m.lines), max(m.lines)
                if any(lo <= l <= hi for l in direct): prov[m.id] = "direct_change"
                elif any(lo <= l <= hi for l in ins): prov[m.id] = "insertion_only"
                elif any(lo - 1 <= l <= hi + 1 for l in direct | ins): prov[m.id] = "adjacent_margin_only"
        methods = methods[:400]; ms = set(methods)
        out[bid] = {"fixed_revision": fx, "candidate_classes": classes, "methods": methods,
                    "method_lines": {m: size[m] for m in methods},
                    "defective": {m: prov[m] for m in methods if m in prov}}
json.dump(out, open(args.out, "w"), indent=0)
from collections import Counter
print(Counter(p for b in out.values() for p in b["defective"].values()))
