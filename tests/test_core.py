"""Unit tests that run without Defects4J, an LLM API or PyTorch.

    python -m pytest -q tests      (or: python tests/test_core.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aisqa import stats as st  # noqa: E402
from aisqa.agents.coordinator import RLCoordinator  # noqa: E402
from aisqa.agents.roa import ReviewOptimizationAgent  # noqa: E402
from aisqa.agents.tga import TestGenerationAgent  # noqa: E402
from aisqa.dpa.online import OnlineMetricDPA  # noqa: E402
from aisqa.llm import MockLLM, extract_code  # noqa: E402
from aisqa.loop import make_config, make_coordinator, run_cycle  # noqa: E402
from aisqa.metrics import classification_metrics  # noqa: E402
from aisqa.runners.java_utils import changed_lines, extract_methods, mask_java  # noqa: E402
from aisqa.runners.simulated import SimulatedRunner  # noqa: E402
from aisqa.types import TestCase  # noqa: E402

JAVA = '''package demo;
/** doc { not a brace } */
public class Calc {
    private int base = 0; // field {
    public int add(int a, int b) {
        if (a > 0 && b > 0) { return a + b; }
        String s = "}{";
        return a - b;
    }
    protected static <T> java.util.List<T> wrap(T x) throws Exception {
        for (int i = 0; i < 2; i++) { x.hashCode(); }
        return java.util.Collections.singletonList(x);
    }
}
'''


def test_metrics():
    m = classification_metrics([1, 0, 1, 0], [1, 0, 0, 1], [0.9, 0.1, 0.4, 0.6])
    assert m["accuracy"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5
    assert abs(m["mcc"]) < 1e-9 and abs(m["auc"] - 0.75) < 1e-9


def test_stats():
    assert st.a12([3, 4], [1, 2]) == 1.0 and st.a12([1, 2], [1, 2]) == 0.5
    adj = st.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    ts, s = st.kaplan_meier([1, 2, 3, 4], [1, 1, 0, 1])
    assert list(ts) == [1, 2, 4] and np.allclose(s, [0.75, 0.5, 0.0])
    assert st.km_median([1, 2, 3, 4], [1, 1, 0, 1]) == 2
    assert st.logrank([1, 2, 3], [1, 1, 1], [10, 11, 12], [1, 1, 1]) < 0.05
    assert st.mcnemar_exact([1] * 10, [0] * 10) < 0.01
    assert abs(st.cohen_kappa([1, 0, 1, 1], [1, 0, 1, 1]) - 1) < 1e-12


def test_java_utils():
    masked = mask_java(JAVA)
    assert masked.count("\n") == JAVA.count("\n") and '"}{"' not in masked
    ms = extract_methods(JAVA, "demo.Calc", "demo/Calc.java")
    names = [m.id for m in ms]
    assert names == ["demo.Calc#add(int,int)", "demo.Calc#wrap(T)"], names
    add = ms[0]
    assert add.metrics[1] == 3.0          # 1 + if + &&
    fixed = JAVA.replace("return a - b;", "return a * b;")
    ch = changed_lines(JAVA, fixed)
    assert ch and all(min(add.lines) <= l <= max(add.lines) for l in ch)


NESTED = """package demo;
public class Outer {
    private static final Cmp C1 = new Cmp() {
        public int modify(int v) { return v + 1; }
    };
    private static final Cmp C2 = new Cmp() {
        public int modify(int v) { return v - 1; }
    };
    public int modify(int v) { return v; }
    static class Inner {
        public int modify(int v) { return 2 * v; }
    }
}
"""


def test_nested_method_ids_are_unique():
    ms = extract_methods(NESTED, "demo.Outer", "demo/Outer.java")
    ids = [m.id for m in ms]
    assert len(ids) == len(set(ids)) == 4, ids
    assert set(ids) == {"demo.Outer$1#modify(int)", "demo.Outer$2#modify(int)",
                        "demo.Outer#modify(int)", "demo.Outer$Inner#modify(int)"}, ids
    assert all(m.class_name == "demo.Outer" for m in ms)


def test_coverage_never_exceeds_method_lines():
    from aisqa.types import Outcome

    class ExtraLinesRunner(SimulatedRunner):
        def run(self, test):  # also reports lines outside every method (e.g. field initialisers)
            out = super().run(test)
            return Outcome(out.status, out.message, out.covered | {("x/Other.java", i) for i in range(100_000)})

    runner = ExtraLinesRunner(seed=1)
    cfg = make_config("B2", budget=15)
    res = run_cycle(runner, cfg, TestGenerationAgent(MockLLM("mock"), use_feedback=False))
    assert 0.0 <= res.coverage <= 100.0, res.coverage


D4J_COMPILE_FAIL = """Running ant (compile)...................................................... OK
Running ant (compile.tests)................................................ FAIL
Executed command:  cd /tmp/w/Lang_6/buggy && /opt/defects4j/major/bin/ant -f /opt/defects4j/framework/projects/defects4j.build.xml -Dd4j.home=/opt/defects4j -Dd4j.dir.projects=/opt/defects4j/framework/projects -Dbasedir=/tmp/w/Lang_6/buggy  compile.tests 2>&1
Buildfile: /opt/defects4j/framework/projects/defects4j.build.xml

init:
     [echo] -------- commons-lang3 3.2-SNAPSHOT --------

compile:

compile.tests:
    [javac] Compiling 1 source file to /tmp/w/Lang_6/buggy/target/tests
    [javac] warning: [options] bootstrap class path not set in conjunction with -source 6
    [javac] warning: [options] source value 6 is obsolete and will be removed in a future release
    [javac] warning: [options] target value 1.6 is obsolete and will be removed in a future release
    [javac] warning: [options] To suppress warnings about obsolete options, use -Xlint:-options.
    [javac] /tmp/w/Lang_6/buggy/src/test/java/org/apache/commons/lang3/text/translate/AisqaGenTest0.java:15: error: cannot find symbol
    [javac]             protected int translate(CharSequence input, int index, Writer out) throws IOException {
    [javac]                                                                    ^
    [javac]   symbol: class Writer
    [javac] 1 error
    [javac] 4 warnings

BUILD FAILED
"""


def test_d4j_diagnostics_keep_the_compiler_error():
    from aisqa.runners.defects4j import diagnostics
    d = diagnostics(D4J_COMPILE_FAIL)
    assert d.startswith("AisqaGenTest0.java:15: error: cannot find symbol"), d
    assert "symbol: class Writer" in d[:300] and "Executed command" not in d
    assert diagnostics("no compiler output here") == "no compiler output here"


def test_sh_timeout_kills_process_group_and_does_not_raise():
    import os, tempfile, time
    from aisqa.runners.defects4j import sh
    pidfile = tempfile.mktemp()
    t0 = time.time()
    # a child that starts a grandchild (like defects4j -> ant -> java) and never ends
    rc, out = sh(["sh", "-c", f"sleep 60 & echo $! > {pidfile}; wait"], timeout=1)
    assert rc == 124 and "TIMEOUT" in out and time.time() - t0 < 10, (rc, out)
    pid = int(open(pidfile).read())
    time.sleep(0.5)
    try:
        os.kill(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive, "grandchild survived the timeout"
    os.unlink(pidfile)
    rc, out = sh(["sh", "-c", "echo hi; echo err >&2; exit 3"])
    assert rc == 3 and "hi" in out and "err" in out


def test_openai_client_caps_output_tokens():
    import aisqa.llm as L
    seen = {}

    def fake_post(url, headers, body, retries=5):
        seen.update(body)
        return {"choices": [{"message": {"content": "x"}}], "usage": {}}

    orig, L._post = L._post, fake_post
    try:
        L.OpenAIClient("m").complete("s", "p")
    finally:
        L._post = orig
    assert seen.get("max_tokens") == L.MAX_TOKENS > 0, seen


def test_roa_and_tga():
    roa = ReviewOptimizationAgent(max_attempts=2)
    t = TestCase("T1", "x", "", status="invalid", attempts=0)
    assert roa.decide(t).action == "patch"
    t.attempts = 2
    assert roa.decide(t).action == "discard"
    t.status, t.defect_revealing = "failing", True
    assert roa.decide(t).action == "escalate"
    assert extract_code("text\n```java\nclass A{}\n```") == "class A{}"


def test_ppo_learns_simple_bandit():
    c = RLCoordinator(seed=0, lr_actor=0.5)
    s = np.array([0, 0, 0, 0, 1, 0, 1.0])
    mask = np.array([True, True, True])
    for _ in range(60):
        for _ in range(10):
            a = c.act(s, mask)
            c.record(1.0 if a == 1 else 0.0)
        c.end_episode()
    assert np.argmax(c._pi(s, mask)) == 1


def test_loop_end_to_end():
    r = SimulatedRunner(seed=1)
    dpa = OnlineMetricDPA(online=True)
    dpa.fit(r.methods(), [int(m.id in r.ground_truth()) for m in r.methods()])
    for key in ["B2", "B3", "A1", "A2", "FULL"]:
        cfg = make_config(key, budget=15)
        res = run_cycle(SimulatedRunner(seed=2), cfg, TestGenerationAgent(MockLLM("m"), cfg.exec_feedback),
                        dpa if cfg.use_dpa else None, make_coordinator(cfg))
        assert res.n_tests + res.action_freq["retrain"] == 15
        assert 0 <= res.coverage <= 100 and res.llm_calls == res.n_tests


def test_matched_warmup_clones_are_identical_and_independent():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from common import clone_dpa, code_hash
    r = SimulatedRunner(seed=1)
    ms, y = r.methods(), [int(m.id in r.ground_truth()) for m in r.methods()]
    base = OnlineMetricDPA(online=True, seed=0)
    base.fit(ms, y)
    a, b = clone_dpa(base, online=False), clone_dpa(base, online=True)
    sa, sb, s0 = a.score(ms), b.score(ms), base.score(ms)
    assert sa == sb == s0                      # identical state before any update
    assert a.online is False and b.online is True
    assert b.update(ms[:5], [1] * 5) and not a.update(ms[:5], [1] * 5)
    assert a.score(ms) == s0 and b.score(ms) != s0   # clones are independent
    assert base.score(ms) == s0
    assert len(code_hash()) == 16


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
