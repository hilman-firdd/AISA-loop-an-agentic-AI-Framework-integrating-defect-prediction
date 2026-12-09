"""Defects4J runner (requires a working `defects4j` CLI on PATH).

Setup on the experiment machine (Linux/macOS, Java 11, Perl):
    git clone https://github.com/rjust/defects4j && cd defects4j
    cpanm --installdeps . && ./init.sh && export PATH=$PATH:$(pwd)/framework/bin

Each generated test is evaluated in isolation: written into the test source
tree, compiled, executed (and re-run to detect flakiness), its coverage
collected, then removed. A failing test is confirmed as defect revealing
when it fails on the buggy version and passes on the fixed version.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from ..types import MethodInfo, Outcome, TestCase
from .base import Runner
from .java_utils import changed_lines, extract_methods, file_history

D4J = "defects4j"


def sh(args, cwd=None, timeout=1800):
    """Run a command and return (returncode, stdout + stderr).

    On timeout the whole process group is killed (defects4j starts ant, which starts java: a
    generated test stuck in an infinite loop would otherwise keep burning a core forever) and
    (124, ...TIMEOUT...) is returned instead of raising, so one non-terminating test is just an
    invalid test and cannot abort the seed."""
    p = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        return 124, f"{out}\n{err}\nTIMEOUT: command exceeded {timeout}s and was killed"
    return p.returncode, out + "\n" + err


_JAVAC = re.compile(r"^\s*\[javac\] ?(.*)$")


def diagnostics(out: str, limit: int = 4000) -> str:
    """The javac diagnostics of a failed `defects4j compile`/`test`, without the ant/defects4j
    boilerplate (step banner, executed command, buildfile, -source/-target option warnings)
    that precedes them: ~1.1k chars that would otherwise fill the feedback budget the loop
    gives the TGA (message[:300] / [:1500]). Falls back to the raw tail if there is no error."""
    lines = [m.group(1) for m in map(_JAVAC.match, out.splitlines()) if m]
    first = next((i for i, l in enumerate(lines) if re.search(r"\berror:", l)), None)
    if first is None:
        return out[-limit:]
    lines = [re.sub(r"^/\S*/([^/\s]+\.java):", r"\1:", l) for l in lines[first:]]
    return "\n".join(lines)[:limit]


class Defects4JRunner(Runner):
    def __init__(self, project: str, bug_id: int, workdir: str | Path, reruns: int = 5,
                 rerun_passing: bool = False, include_relevant: bool = False,
                 max_methods: int = 400):
        self.project, self.bug_id = project, bug_id
        self.root = Path(workdir) / f"{project}_{bug_id}"
        self.buggy, self.fixed = self.root / "buggy", self.root / "fixed"
        self.reruns, self.rerun_passing = reruns, rerun_passing
        self.include_relevant, self.max_methods = include_relevant, max_methods
        self._checkout()
        self.src_dir = self._export("dir.src.classes", self.buggy)
        self.test_dir = self._export("dir.src.tests", self.buggy)
        self.test_dir_fixed = self._export("dir.src.tests", self.fixed)
        self.modified = [c for c in self._export("classes.modified", self.buggy).split() if c]
        classes = list(self.modified)
        if include_relevant:
            classes += [c for c in self._export("classes.relevant", self.buggy).split()
                        if c and c not in classes]
        self._load_methods(classes)

    # ------------------------------------------------------------------ setup
    def _checkout(self):
        for ver, path in (("b", self.buggy), ("f", self.fixed)):
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                code, out = sh([D4J, "checkout", "-p", self.project, "-v", f"{self.bug_id}{ver}",
                                "-w", str(path)])
                if code:
                    raise RuntimeError(out)
                code, out = sh([D4J, "compile", "-w", str(path)])
                if code:
                    raise RuntimeError(f"compile failed for {path}:\n{out[-3000:]}")

    def _export(self, prop, wd) -> str:
        code, out = sh([D4J, "export", "-p", prop, "-w", str(wd)])
        # defects4j prints the value on stdout; strip framework log lines
        lines = [l for l in out.splitlines() if l.strip() and not l.startswith("Running ")]
        return "\n".join(lines).strip() if prop.startswith("classes") else lines[0].strip()

    def _class_file(self, wd, cls):
        return Path(wd) / self.src_dir / (cls.split("$")[0].replace(".", "/") + ".java")

    def _load_methods(self, classes):
        self._methods, self._defective = [], set()
        for cls in classes:
            fb, ff = self._class_file(self.buggy, cls), self._class_file(self.fixed, cls)
            if not fb.exists():
                continue
            src = fb.read_text(errors="replace")
            rel = str(fb.relative_to(self.buggy / self.src_dir))
            hist = file_history(self.buggy, str(fb.relative_to(self.buggy)))
            ms = extract_methods(src, cls, rel)
            for m in ms:
                m.history = hist
                m.metrics = m.metrics + [float(len(hist))]
            if cls in self.modified and ff.exists():
                ch = changed_lines(src, ff.read_text(errors="replace"))
                for m in ms:
                    lo, hi = min(m.lines) - 1, max(m.lines) + 1
                    if any(lo <= l <= hi for l in ch):
                        self._defective.add(m.id)
            self._methods.extend(ms)
        self._methods = self._methods[: self.max_methods]
        self._by_id = {m.id: m for m in self._methods}

    # ------------------------------------------------------------------ API
    def methods(self):
        return self._methods

    def ground_truth(self):
        return set(self._defective)

    def _test_path(self, wd, test_dir, test: TestCase) -> tuple[Path, str]:
        m = self._by_id[test.target]
        pkg = m.class_name.rsplit(".", 1)[0] if "." in m.class_name else ""
        code = test.code
        if pkg and not re.search(r"^\s*package\s", code, re.M):
            code = f"package {pkg};\n" + code
        path = Path(wd) / test_dir / pkg.replace(".", "/") / f"{test.id}.java"
        return path, (f"{pkg}." if pkg else "") + test.id, code

    def _exec(self, wd, test_dir, test) -> tuple[str, str, Path]:
        path, fqcn, code = self._test_path(wd, test_dir, test)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
        rc, out = sh([D4J, "compile", "-w", str(wd)])
        if rc:
            return "invalid", diagnostics(out), path
        statuses, msg = [], ""
        n = 1 + (self.reruns - 1 if self.reruns > 1 else 0)
        for i in range(n):
            ft = Path(wd) / "failing_tests"
            ft.unlink(missing_ok=True)
            rc, out = sh([D4J, "test", "-w", str(wd), "-t", f"{fqcn}::testGenerated"], timeout=900)
            failed = ft.exists() and ft.read_text().strip() != ""
            if rc and not failed:
                return "invalid", diagnostics(out), path
            statuses.append(failed)
            if failed:
                msg = ft.read_text()[:4000]
            if i == 0 and not failed and not self.rerun_passing:
                break
        if len(set(statuses)) > 1:
            return "flaky", msg, path
        return ("failing" if statuses[0] else "passing"), msg, path

    def run(self, test: TestCase) -> Outcome:
        status, msg, path = self._exec(self.buggy, self.test_dir, test)
        covered = set()
        if status in ("passing", "failing"):
            covered = self._coverage(test)
        path.unlink(missing_ok=True)
        return Outcome(status, msg, covered)

    # Coverage receipts (patch 0008): one entry per coverage call, so that every counted line can be tied
    # to a fresh report of this test. A missing or failed report is recorded as such, never as zero coverage
    # of a stale file.
    coverage_receipts: list

    def reset_receipts(self):
        self.coverage_receipts = []
        (self.buggy / "coverage.xml").unlink(missing_ok=True)

    def _coverage(self, test) -> set:
        if not hasattr(self, "coverage_receipts"):
            self.coverage_receipts = []
        _p, fqcn, _c = self._test_path(self.buggy, self.test_dir, test)
        inst = self.root / "instrument.txt"
        inst.write_text("\n".join(sorted({m.class_name for m in self._methods})))
        path, _, code = self._test_path(self.buggy, self.test_dir, test)
        path.write_text(code)
        xml = self.buggy / "coverage.xml"
        xml.unlink(missing_ok=True)                     # never read a report left by an earlier test or arm
        rc, out = sh([D4J, "coverage", "-w", str(self.buggy), "-t", f"{fqcn}::testGenerated", "-i", str(inst)])
        receipt = {"test": test.id, "target": test.target, "rc": rc, "report": xml.exists(), "lines": 0}
        self.coverage_receipts.append(receipt)
        cov = set()
        if rc != 0 or not xml.exists():
            receipt["status"] = "missing_report"
            return cov
        receipt["status"] = "fresh_report"
        if xml.exists():
            for c in ET.parse(xml).getroot().iter("class"):
                fname = c.get("filename", "")
                for ln in c.iter("line"):
                    if int(ln.get("hits", "0")) > 0:
                        cov.add((fname, int(ln.get("number"))))
        receipt["lines"] = len(cov)
        return cov

    def confirm_defect(self, test: TestCase) -> bool:
        status, _msg, path = self._exec(self.fixed, self.test_dir_fixed, test)
        path.unlink(missing_ok=True)
        return status == "passing"

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)
