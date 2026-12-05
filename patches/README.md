# Fixes applied before the Defects4J runs (2026-11-29)

Each patch fixes an implementation defect found while validating the pipeline on Defects4J. None of them changes the experiment design, the configurations, the prompts' wording, the truncation limits, the PPO coordinator or the statistics. The original files are kept next to the diffs (`*.orig`). To revert a patch, copy the `.orig` file back.

| Patch | File | Defect | Effect before the fix |
|---|---|---|---|
| 0001 | `aisqa/runners/java_utils.py` | Methods of nested and anonymous classes got the outer class's ID, so IDs collided (267 unique IDs for 326 methods, bugs 1–12). | Wrong ground truth (up to 13 "defective" methods for Lang-8), and the TGA received the wrong method source. |
| 0002 | `aisqa/loop.py` | The coverage numerator counted every covered line of the file, but the denominator counted only method lines. | Coverage was inflated (Lang-5 showed 100%; synthetic test showed 7139%). |
| 0003 | `aisqa/dpa/code_dpa.py` | The CodeBERT embedding cache was keyed by method ID, which is the same across bug versions even when the code differs. Each DPA also loaded its own CodeBERT, and the seed was set before CodeBERT loading. | Stale embeddings across bugs; about 2 GB per process; DPANet initialisation depended on model loading. |
| 0004 | `aisqa/llm.py` | The OpenAI-compatible client sent no `max_tokens`. With Ollama's `--context-shift`, a degenerate generation never ends. The timeout was fixed at 300 s. | The run crashed on Lang-7 FULL: one call ran past 6000 tokens, then 5 × 300 s timeouts. Cap is now 4096, the same as the Anthropic client. The timeout is configurable (the driver uses 1800 s because parallel seeds queue on one server). |
| 0005 | `aisqa/runners/defects4j.py` | An invalid test's message was the raw `defects4j compile` output, whose first ~1.1k characters are the ant banner, the executed command and the `-source 6` warnings. | The loop's feedback (`message[:300]`) held no compiler error at all, and patch prompts (`[:1500]`) held at most the first error line. The message now starts at the first javac `error:` line; the limits are unchanged. |
| 0006 | `experiments/run_defects4j.py` (+ new `experiments/checkpoint.py`) | Not a defect in the method: the runner had no checkpointing, so stopping or crashing (sleep, power loss) lost the whole seed (1–2 days). | A checkpoint is now saved after the warm-up and after every (bug, config) cycle. It holds the DPAs, coordinators, the global/torch RNG states, the TGA counter and the results-file size, and the results file is fsynced first. `--resume` restores that state and truncates the results file to the recorded size. Equivalence test (mock LLM, real D4J, CodeDPA): the results file of a run that was SIGKILLed mid-bug (automatic retry) and later killed with kill -9 and continued with resume.sh is identical to an uninterrupted run (18/18 records). The saved PPO weights differ by ≤1e-8, the same as between two uninterrupted runs (numpy float nondeterminism). |
| 0007 | `aisqa/runners/defects4j.py` | `sh()` used `subprocess.run(timeout=...)`: a generated test stuck in an infinite loop made `defects4j test` exceed 900 s, the `TimeoutExpired` was not caught, and the whole seed crashed. The timeout also killed only the direct child, so the java process of the stuck test kept running and burning a core. | Seed 3 crashed on 2 Dec 2026 (13:43, Lang-12, a B2 cycle, its test AisqaGenTest1601) and was resumed by the driver. The command's whole process group is now killed on timeout and `sh()` returns code 124, so the test counts as `invalid` and the cycle continues. Applied mid-run: seeds restarted after 13:47 on 2 Dec use it, the others pick it up at their next restart. |

Regression tests were added to `tests/test_core.py`: nested IDs, the coverage bound, D4J diagnostics, the output cap and the `sh()` timeout.

Infrastructure (no effect on logic):
- `docker/Dockerfile.defects4j*`: Defects4J v3.0.1, Java 11, Perl; the `-torch` image adds torch, transformers and an offline copy of codebert-base.
- `configs/Modelfile.qwen2.5-coder-7b-ctx16k`: the same weights as `qwen2.5-coder:7b` with `num_ctx 16384`. Ollama's default context (1024) silently truncated prompts from the front.
- `scripts/run_d4j_docker.sh`: runs one container per seed, can resume, drops deprecated D4J bugs (2, 18, 25 in 1–40), writes a provenance manifest and merges the seeds into `results/d4j/Lang.jsonl`.

Superseded runs are kept in `results/_superseded/`. Each has a README saying why, and none of them should be reported.

## Stop / resume

- Stop: `scripts/stop_d4j.sh`. Each seed keeps everything up to its last finished (bug, config) cycle.
- Resume: `bash results/d4j/resume.sh`, which the driver writes with the exact settings of the run. Run it after a stop, a crash, a reboot or a power loss. Seeds that are finished (`seedN/.done`) are skipped, and unfinished seeds continue from `seedN/checkpoint.pkl`.
- During a run, a failed seed attempt (for example after sleep/wake) is retried up to 6 times. Each retry waits for Docker and Ollama (and starts them if needed) and then resumes from the checkpoint.
- The driver, `resume.sh` and the automatically started `ollama serve` run in their own session (`setsid`), so closing the terminal, VS Code or Claude does not kill the run.
- `caffeinate` keeps the Mac awake while the driver runs, but only on AC power and with the lid open.
