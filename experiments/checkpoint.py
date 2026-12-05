"""Bug-level checkpoint/resume for run_defects4j.py (added 2026-11-29; see patches/README.md).

A checkpoint is written after the warm-up and after every (bug, configuration) cycle. It holds the
complete cross-bug state of the seed in progress: the DPAs and coordinators (with their own
RNGs), the global `random`/NumPy/torch RNG states, the TGA test-class counter (the class
name appears in the prompt) and the size of the results file. Resuming restores that state,
truncates the results file to the recorded size (dropping the records of a bug that was
interrupted half-way) and continues with the next bug, so the computation is the same as an
uninterrupted run. Not restored: the frozen CodeBERT embedding cache (recomputed on demand)
and anything on the LLM server side.
"""
from __future__ import annotations

import itertools
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np

from aisqa.agents import tga as tga_mod


def _counter_value() -> int:
    # itertools.count has no public accessor; repr is "count(N)"
    return int(repr(tga_mod._counter)[len("count("):-1])


def _fsync(path: Path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def save(path: Path, *, seed: int, next_bug: int, next_cfg: int, jsonl: Path, dpas: dict,
         coords: dict):
    torch = sys.modules.get("torch")
    if jsonl.exists():
        _fsync(jsonl)        # records the checkpoint points to must be on disk first (power loss)
    berts = {k: d.bert for k, d in dpas.items() if hasattr(d, "bert")}
    try:
        for k in berts:                      # the frozen shared CodeBERT is not part of the state
            dpas[k].bert = None
        state = {"seed": seed, "next_bug": next_bug, "next_cfg": next_cfg,
                 "jsonl_bytes": jsonl.stat().st_size if jsonl.exists() else 0,
                 "dpas": dpas, "coords": coords,
                 "py_random": random.getstate(), "np_random": np.random.get_state(),
                 "torch_rng": torch.get_rng_state() if torch is not None else None,
                 "tga_counter": _counter_value()}
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)                # atomic: a crash never leaves a half-written checkpoint
        _fsync(path.parent)
    finally:
        for k, b in berts.items():
            dpas[k].bert = b


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def restore(state: dict) -> tuple[dict, dict]:
    """Re-install the global RNG/counter state; returns (dpas, coords)."""
    dpas = state["dpas"]
    for d in dpas.values():
        if hasattr(d, "bert"):
            from aisqa.dpa.code_dpa import shared_codebert
            d.bert = shared_codebert()
    random.setstate(state["py_random"])
    np.random.set_state(state["np_random"])
    if state["torch_rng"] is not None:
        import torch
        torch.set_rng_state(state["torch_rng"])
    tga_mod._counter = itertools.count(state["tga_counter"])
    return dpas, state["coords"]


def truncate(jsonl: Path, size: int):
    if jsonl.exists() and jsonl.stat().st_size > size:
        with open(jsonl, "r+b") as f:
            f.truncate(size)
