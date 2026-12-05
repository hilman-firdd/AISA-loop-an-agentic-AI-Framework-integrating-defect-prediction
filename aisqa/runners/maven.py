"""Generic Maven + JaCoCo runner for the microservice systems (RQ3, RQ4).

A defect is replayed from history: the buggy version is the parent of the
fix commit and the fixed version is the fix commit itself. Commands are
templates from the system configuration (see configs/microservice_example.json).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from ..types import MethodInfo, Outcome, TestCase
from .base import Runner
from .java_utils import changed_lines, extract_methods, file_history


def sh(cmd: str, cwd, timeout=1800):
    p = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + "\n" + p.stderr


class MavenReplayRunner(Runner):
    def __init__(self, cfg: dict, defect: dict, workdir: str | Path, reruns: int = 5):
        self.cfg, self.defect, self.reruns = cfg, defect, reruns
        self.root = Path(workdir) / f"{cfg['system']}_{defect['id']}"
        self.buggy, self.fixed = self.root / "buggy", self.root / "fixed"
        mod = defect.get("module", cfg.get("module", "."))
        self.mod_b, self.mod_f = self.buggy / mod, self.fixed / mod
        for path, rev in ((self.buggy, f"{defect['fix_commit']}~1"), (self.fixed, defect["fix_commit"])):
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["git", "clone", "-q", cfg["repo"], str(path)], check=True)
                subprocess.run(["git", "-C", str(path), "checkout", "-q", rev], check=True)
        self._load_methods()

    def _changed_files(self):
        out = subprocess.run(["git", "-C", str(self.fixed), "diff", "--name-only", "HEAD~1", "HEAD"],
                             capture_output=True, text=True).stdout.split()
        return [f for f in out if f.endswith(".java") and "/test/" not in f]

    def _load_methods(self):
        self._methods, self._defective = [], set()
        src_root = self.mod_b / self.cfg.get("src_dir", "src/main/java")
        changed = {str(Path(f)) for f in self._changed_files()}
        for f in sorted(src_root.rglob("*.java")):
            rel_repo = str(f.relative_to(self.buggy))
            rel_src = str(f.relative_to(src_root))
            cls = rel_src[:-5].replace("/", ".")
            src = f.read_text(errors="replace")
            ms = extract_methods(src, cls, rel_src)
            hist = file_history(self.buggy, rel_repo)
            for m in ms:
                m.history, m.metrics = hist, m.metrics + [float(len(hist))]
            if rel_repo in changed:
                ff = self.fixed / rel_repo
                ch = changed_lines(src, ff.read_text(errors="replace")) if ff.exists() else set()
                for m in ms:
                    if any(min(m.lines) - 1 <= l <= max(m.lines) + 1 for l in ch):
                        self._defective.add(m.id)
            self._methods += ms
        self._by_id = {m.id: m for m in self._methods}

    def methods(self):
        return self._methods

    def ground_truth(self):
        return set(self._defective)

    def _place(self, mod, test):
        m = self._by_id[test.target]
        pkg = m.class_name.rsplit(".", 1)[0] if "." in m.class_name else ""
        code = test.code if re.search(r"^\s*package\s", test.code, re.M) or not pkg else f"package {pkg};\n{test.code}"
        path = mod / self.cfg.get("test_dir", "src/test/java") / pkg.replace(".", "/") / f"{test.id}.java"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
        return path, (f"{pkg}." if pkg else "") + test.id

    def _exec(self, mod, test):
        path, fqcn = self._place(mod, test)
        rc, out = sh(self.cfg["build_cmd"], mod)
        if rc:
            return "invalid", out[-4000:], path
        res = []
        for i in range(self.reruns):
            rc, out = sh(self.cfg["test_cmd"].format(fqcn=fqcn), mod, timeout=900)
            if rc and "BUILD FAILURE" in out and "Tests run" not in out:
                return "invalid", out[-4000:], path
            res.append(rc != 0)
            if i == 0 and rc == 0:
                break
        if len(set(res)) > 1:
            return "flaky", out[-2000:], path
        return ("failing" if res[0] else "passing"), out[-4000:], path

    def run(self, test: TestCase) -> Outcome:
        status, msg, path = self._exec(self.mod_b, test)
        cov = set()
        if status in ("passing", "failing") and self.cfg.get("coverage_cmd"):
            _, fqcn = self._place(self.mod_b, test)
            sh(self.cfg["coverage_cmd"].format(fqcn=fqcn), self.mod_b)
            xml = self.mod_b / self.cfg["coverage_xml"]
            if xml.exists():
                root = ET.parse(xml).getroot()
                for pkg in root.iter("package"):
                    for sf in pkg.iter("sourcefile"):
                        fname = f"{pkg.get('name')}/{sf.get('name')}"
                        for ln in sf.iter("line"):
                            if int(ln.get("ci", "0")) > 0:
                                cov.add((fname, int(ln.get("nr"))))
        path.unlink(missing_ok=True)
        return Outcome(status, msg, cov)

    def confirm_defect(self, test: TestCase) -> bool:
        status, _m, path = self._exec(self.mod_f, test)
        path.unlink(missing_ok=True)
        return status == "passing"

    def existing_suite_detects(self) -> bool:
        """B1: does the existing suite fail on buggy and pass on fixed?"""
        rb, _ = sh(self.cfg["suite_cmd"], self.mod_b, timeout=3600)
        rf, _ = sh(self.cfg["suite_cmd"], self.mod_f, timeout=3600)
        return rb != 0 and rf == 0

    def suite_verdicts(self, which: str = "buggy") -> dict:
        """Run the existing suite and return {test class: (failed, seconds)}."""
        from ..agents.prioritizer import surefire_verdicts
        mod = self.mod_b if which == "buggy" else self.mod_f
        sh(self.cfg["suite_cmd"], mod, timeout=3600)
        return surefire_verdicts(mod)

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)
